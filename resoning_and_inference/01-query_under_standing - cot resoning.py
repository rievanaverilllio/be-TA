# -*- coding: utf-8 -*-
"""Query understanding and SQL generation pipeline using SPLADE + Llama."""

from __future__ import annotations

import atexit
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
from llama_cpp import Llama, LlamaGrammar

# =========================
# 1. Paths & configuration
# =========================
BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "gguf-van" / "merged-llama3-instruct-sql.Q8_0.gguf"
# if not MODEL_PATH.exists():
#     MODEL_PATH = BASE / "model-gguf" / "merged-llama3-instruct-sql.Q8_0.gguf"
DB_SQL_PATH = BASE / "db.sql"
TEXT_INDEXING_PATH = BASE / "pre-processing-model" / "04-text_indexing.py"
SCHEMA_DESC_DIR = BASE / "pre-processing-model" / "03-schema-description"
VECTOR_STORE_DIR = BASE / "pre-processing-model" / ".vector_store"

# ====================================
# BLOK 1: FINE-TUNING (MODEL LIFECYCLE)
# Training Dataset -> LLM Fine Tuned -> Runtime Loader
# ====================================
_llm: Optional[Llama] = None
_llm_ctx = 8192  # default context size 8192 (mencegah overflow context GGML_ASSERT)
_last_preselected_tables: Optional[List[str]] = None
_splade_mod = None
_reasoning_grammar_cache: Dict[str, LlamaGrammar] = {}
_schema_cache: Optional[Dict[str, Any]] = None
_fk_cache: Optional[List[Dict[str, str]]] = None
_key_cols_cache: Optional[Dict[str, Dict[str, List[str]]]] = None
_db_sql_schema_cache: Optional[Dict[str, set[str]]] = None
_sqlglot_cache: Optional[Dict[str, Any]] = None


def _build_reasoning_trace_json_schema(
    *,
    candidates: Sequence[str],
    allowed_tables: Sequence[str],
    limit: int,
) -> Dict[str, Any]:
    allowed_table_values = list(dict.fromkeys([str(t).strip() for t in (allowed_tables or []) if str(t).strip()]))
    candidate_values = list(dict.fromkeys([str(c).strip() for c in (candidates or []) if str(c).strip()]))

    selected_col_item_schema = {"type": "string", "enum": candidate_values} if candidate_values else {"type": "string"}
    required_table_item_schema = {"type": "string", "enum": allowed_table_values} if allowed_table_values else {"type": "string"}

    return {
        "type": "object",
        "additionalProperties": True,
        "required": ["reasoning_steps", "intent", "required_tables", "selected_columns", "join_needed", "nested_needed", "advanced_aggregation_needed"],
        "properties": {
            "reasoning_steps": {"type": "string"},
            "intent": {"type": "string"},
            "required_tables": {
                "type": "array",
                "items": required_table_item_schema,
                "minItems": 1,
            },
            "selected_columns": {
                "type": "array",
                "items": selected_col_item_schema,
                "minItems": 1,
                "maxItems": max(1, int(limit)),
            },
            "join_needed": {"type": "boolean"},
            "nested_needed": {"type": "boolean"},
            "advanced_aggregation_needed": {"type": "boolean"},
            "nested_pattern": {
                "type": "string",
                "enum": ["none", "scalar_comparison", "in_subquery", "correlated_lookup", "having_subquery"]
            }
        }
    }


# ===============================================
# BLOK 2: PRE-PROCESSING (SCHEMA & INDEXING ASSETS)
# Database Schema -> Schema Description -> Embedding -> Text Indexing
# ===============================================


@dataclass
class VectorStoreArtifacts:
    """Light-weight container for vector store assets."""

    tables_meta: List[Dict[str, Any]]
    columns_meta: List[Dict[str, Any]]
    table_embeddings: np.ndarray
    column_embeddings: np.ndarray


# =========================
# 2. LLM lifecycle helpers
# =========================
def get_llm() -> Llama:
    """Initialize the Llama model lazily and reuse the instance."""

    global _llm
    if _llm is None:
        _llm = Llama(
            model_path=str(MODEL_PATH),
            n_ctx=_llm_ctx,
            n_threads=12,
            n_batch=1024,       # [OPT] dinaikkan dari 512 untuk throughput lebih baik
            use_mlock=True,     # [OPT] lock model di RAM, cegah swap ke disk
            n_gpu_layers=0,
            verbose=False,
        )
    return _llm


def close_llm() -> None:
    """Release Llama resources at interpreter shutdown."""

    global _llm
    if _llm is not None:
        try:
            _llm.close()
        except Exception:
            pass
        _llm = None


atexit.register(close_llm)


def _stream_llm_text(
    prompt: str,
    max_tokens: int,
    *,
    grammar: Optional[LlamaGrammar] = None,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repeat_penalty: float = 1.05,
    interrupt_message: Optional[str] = None,
) -> str:
    """Utility to stream text generations from the fine-tuned LLM."""

    llm = get_llm()
    output_chunks: List[str] = []
    try:
        for token in llm(
            prompt,
            max_tokens=max_tokens,
            stream=True,
            grammar=grammar,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
        ):
            output_chunks.append(token["choices"][0]["text"])
    except KeyboardInterrupt:
        if interrupt_message:
            print(interrupt_message)
    return "".join(output_chunks)


def _get_reasoning_grammar(
    *,
    candidates: Sequence[str],
    allowed_tables: Sequence[str],
    limit: int,
) -> LlamaGrammar:
    """Build and cache dynamic grammar for constrained reasoning JSON output."""
    # =========================================================================
    # [THESIS CORE COMPONENT: JSON Grammar Constrained Generation]
    # Digunakan untuk memaksa Llama-3.2-3B menghasilkan JSON yang 100% valid
    # sehingga tidak terjadi error format saat penalaran semantik (CoT).
    # =========================================================================

    schema = _build_reasoning_trace_json_schema(
        candidates=candidates,
        allowed_tables=allowed_tables,
        limit=limit,
    )
    schema_json = json.dumps(schema, ensure_ascii=False, sort_keys=True)
    cached = _reasoning_grammar_cache.get(schema_json)
    if cached is not None:
        return cached

    grammar = LlamaGrammar.from_json_schema(schema_json, verbose=False)
    _reasoning_grammar_cache[schema_json] = grammar
    return grammar


def _get_sqlglot() -> Dict[str, Any]:
    """Lazily import sqlglot to keep startup resilient across environments."""

    global _sqlglot_cache
    if _sqlglot_cache is not None:
        return _sqlglot_cache

    try:
        sqlglot_mod = importlib.import_module("sqlglot")
        errors_mod = importlib.import_module("sqlglot.errors")
    except Exception as exc:
        raise RuntimeError(
            "sqlglot is required for AST-based SQL validation. Install it with: pip install sqlglot"
        ) from exc

    _sqlglot_cache = {
        "exp": sqlglot_mod.exp,
        "parse_one": sqlglot_mod.parse_one,
        "ParseError": errors_mod.ParseError,
    }
    return _sqlglot_cache


# =========================
# 3. SPLADE module utilities
# =========================
def _load_splade_module():
    """Load the SPLADE helper module on demand with corruption recovery."""

    global _splade_mod
    if _splade_mod is not None and not hasattr(_splade_mod, "load_schema_items"):
        _splade_mod = None
        sys.modules.pop("text_indexing_module", None)

    if _splade_mod is None:
        spec = importlib.util.spec_from_file_location("text_indexing_module", str(TEXT_INDEXING_PATH))
        if spec is None or spec.loader is None:
            raise ImportError(f"Tidak bisa memuat modul SPLADE dari: {TEXT_INDEXING_PATH}")
        mod_temp = importlib.util.module_from_spec(spec)
        sys.modules["text_indexing_module"] = mod_temp
        try:
            spec.loader.exec_module(mod_temp)
            _splade_mod = mod_temp
        except Exception as e:
            _splade_mod = None
            sys.modules.pop("text_indexing_module", None)
            raise e
    return _splade_mod


def _load_schema_documents(mod, use_desc: bool, include_table_desc: bool):
    return mod.load_schema_items(
        str(SCHEMA_DESC_DIR.resolve()),
        use_descriptions=use_desc,
        include_table_desc_in_column_doc=include_table_desc,
        only_description=True,
    )


def _load_vector_store(mod) -> Optional[VectorStoreArtifacts]:
    if not VECTOR_STORE_DIR.exists():
        return None
    try:
        store = mod.load_vector_store(str(VECTOR_STORE_DIR))
    except Exception:
        return None
    return VectorStoreArtifacts(
        tables_meta=store["tables"]["meta"],
        columns_meta=store["columns"]["meta"],
        table_embeddings=store["tables"]["embs"],
        column_embeddings=store["columns"]["embs"],
    )


def _filter_docs_by_tables(tables_doc, columns_doc, allowed_tables: Sequence[str]):
    allowed = set(allowed_tables)
    filtered_tables = [t for t in tables_doc if t["table"] in allowed]
    filtered_columns = [c for c in columns_doc if c["table"] in allowed]
    return filtered_tables, filtered_columns


def _filter_vector_store(vector_store: Optional[VectorStoreArtifacts], allowed_tables: Sequence[str]):
    if vector_store is None:
        return None
    allowed = set(allowed_tables)
    tbl_idxs = [i for i, meta in enumerate(vector_store.tables_meta) if meta["table"] in allowed]
    col_idxs = [i for i, meta in enumerate(vector_store.columns_meta) if meta["table"] in allowed]
    if not tbl_idxs or not col_idxs:
        return None
    return VectorStoreArtifacts(
        tables_meta=[vector_store.tables_meta[i] for i in tbl_idxs],
        columns_meta=[vector_store.columns_meta[i] for i in col_idxs],
        table_embeddings=vector_store.table_embeddings[tbl_idxs, :],
        column_embeddings=vector_store.column_embeddings[col_idxs, :],
    )


def _tables_block_from_description() -> str:
    table_desc_map = _load_schema_description()
    lines = []
    for table, info in table_desc_map.items():
        desc = (info.get("table_description") or "").strip().replace("\n", " ")
        if len(desc) > 180:
            desc = desc[:177] + "..."
        lines.append(f"{table}: {desc}")
    return "\n".join(lines)


def _tables_block_from_description_for_tables(table_names: Sequence[str]) -> str:
    table_desc_map = _load_schema_description()
    lines: List[str] = []
    for table in table_names:
        info = table_desc_map.get(table, {}) if isinstance(table_desc_map, dict) else {}
        desc = (info.get("table_description") or "").strip().replace("\n", " ")
        if len(desc) > 180:
            desc = desc[:177] + "..."
        lines.append(f"{table}: {desc}")
    return "\n".join(lines)


def _rank_tables_by_candidate_frequency(candidates: Sequence[str], top_n: int) -> List[str]:
    """Rank tables by how often they appear in the candidate column list."""

    counts: Dict[str, int] = {}
    order: List[str] = []
    for item in candidates:
        if "." not in item:
            continue
        table = item.split(".", 1)[0].strip()
        if not table:
            continue
        if table not in counts:
            counts[table] = 0
            order.append(table)
        counts[table] += 1

    ranked = sorted(order, key=lambda t: (counts.get(t, 0)), reverse=True)
    return ranked[: max(1, top_n)] if ranked else []


def _load_fk_relations() -> List[Dict[str, str]]:
    """Load FK relations from db.sql as joinable column pairs.

    We intentionally read actual schema constraints (FOREIGN KEY) rather than
    inventing joins heuristically.
    """

    global _fk_cache
    if _fk_cache is not None:
        return _fk_cache

    if not DB_SQL_PATH.exists():
        _fk_cache = []
        return _fk_cache

    text = DB_SQL_PATH.read_text(encoding="utf-8", errors="ignore")
    relations: List[Dict[str, str]] = []

    current_table: Optional[str] = None
    in_create = False

    create_re = re.compile(r"^\s*CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+`(?P<table>\w+)`\s*\(", re.IGNORECASE)
    fk_re = re.compile(
        r"FOREIGN\s+KEY\s*\(`(?P<col>\w+)`\)\s+REFERENCES\s+`(?P<ref_table>\w+)`\s*\(`(?P<ref_col>\w+)`\)",
        re.IGNORECASE,
    )
    end_re = re.compile(r"\)\s*ENGINE\s*=", re.IGNORECASE)

    for line in text.splitlines():
        m = create_re.match(line)
        if m:
            current_table = m.group("table")
            in_create = True
            continue

        if in_create and current_table:
            fk_m = fk_re.search(line)
            if fk_m:
                relations.append(
                    {
                        "table": current_table,
                        "column": fk_m.group("col"),
                        "ref_table": fk_m.group("ref_table"),
                        "ref_column": fk_m.group("ref_col"),
                    }
                )

            if end_re.search(line):
                current_table = None
                in_create = False

    _fk_cache = relations
    return _fk_cache


def _load_db_schema_from_db_sql() -> Dict[str, set[str]]:
    """Parse db.sql CREATE TABLE blocks to get table->columns.

    This is used for schema validity checks and intentionally references db.sql directly.
    """

    global _db_sql_schema_cache
    if _db_sql_schema_cache is not None:
        return _db_sql_schema_cache

    if not DB_SQL_PATH.exists():
        _db_sql_schema_cache = {}
        return _db_sql_schema_cache

    text = DB_SQL_PATH.read_text(encoding="utf-8", errors="ignore")
    create_re = re.compile(
        r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?`(?P<table>\w+)`\s*\(",
        re.IGNORECASE,
    )
    col_re = re.compile(r"^\s*`(?P<col>[^`]+)`\s+", re.IGNORECASE)
    end_re = re.compile(r"\)\s*ENGINE\s*=", re.IGNORECASE)

    schema: Dict[str, set[str]] = {}
    current_table: Optional[str] = None
    in_create = False

    for line in text.splitlines():
        m = create_re.match(line)
        if m:
            current_table = m.group("table")
            in_create = True
            schema.setdefault(current_table.lower(), set())
            continue

        if in_create and current_table:
            cm = col_re.match(line)
            if cm:
                col = cm.group("col").strip()
                if col:
                    schema[current_table.lower()].add(col.lower())

            if end_re.search(line):
                current_table = None
                in_create = False

    _db_sql_schema_cache = schema
    return _db_sql_schema_cache


# =========================================================================
# [THESIS CORE COMPONENT: AST Parsing for Self-Correction Feedback]
# Membedah query menggunakan AST (sqlglot) untuk mengekstrak tabel/kolom fiktif
# sehingga pesan error (feedback) untuk Llama menjadi spesifik dan akurat.
# =========================================================================
def _parse_sql_ast(sql: str) -> tuple[Optional[Any], Optional[str]]:
    """Parse SQL into AST using sqlglot (MySQL dialect)."""

    candidate = _clean_sql(sql or "")
    if not candidate.strip():
        return None, "Empty SQL"

    sqlglot_parts = _get_sqlglot()
    parse_one_fn = sqlglot_parts["parse_one"]
    parse_error_type = sqlglot_parts["ParseError"]

    try:
        parsed = parse_one_fn(candidate, read="mysql")
    except parse_error_type as exc:
        return None, str(exc)
    except Exception as exc:
        return None, str(exc)
    return parsed, None


def _extract_tables_and_aliases_ast(expression: Any) -> tuple[set[str], Dict[str, str]]:
    """Extract table names and aliases from a sqlglot AST."""

    exp_mod = _get_sqlglot()["exp"]

    tables: set[str] = set()
    alias_map: Dict[str, str] = {}

    for table_expr in expression.find_all(exp_mod.Table):
        table_name = (table_expr.name or "").strip().lower()
        if not table_name:
            continue
        tables.add(table_name)

        alias_name = ""
        alias_expr = table_expr.args.get("alias")
        if isinstance(alias_expr, exp_mod.TableAlias):
            alias_name = (alias_expr.name or "").strip().lower()
        elif isinstance(alias_expr, exp_mod.Identifier):
            alias_name = (alias_expr.name or "").strip().lower()

        if alias_name and alias_name != table_name:
            alias_map[alias_name] = table_name

    return tables, alias_map


def _extract_unknown_columns_from_ast(
    expression: Any,
    *,
    schema: Dict[str, set[str]],
) -> tuple[List[str], List[str]]:
    """Return (unknown_qualified, unknown_unqualified) from sqlglot AST."""

    exp_mod = _get_sqlglot()["exp"]

    referenced_tables, alias_map = _extract_tables_and_aliases_ast(expression)
    union_cols: set[str] = set()
    for table in referenced_tables:
        union_cols |= schema.get(table, set())

    unknown_qualified: List[str] = []
    unknown_unqualified: List[str] = []

    for col_expr in expression.find_all(exp_mod.Column):
        col_name = (col_expr.name or "").strip().lower()
        if not col_name or col_name == "*":
            continue

        table_qualifier = (col_expr.table or "").strip().lower()
        if table_qualifier:
            table_name = alias_map.get(table_qualifier, table_qualifier)
            if table_name in schema:
                if col_name not in schema.get(table_name, set()):
                    unknown_qualified.append(f"{table_name}.{col_name}")
            else:
                unknown_qualified.append(f"{table_name}.{col_name}")
            continue

        if referenced_tables and col_name not in union_cols:
            unknown_unqualified.append(col_name)

    # de-dup preserve order
    uq_seen: set[str] = set()
    uq: List[str] = []
    for item in unknown_qualified:
        if item in uq_seen:
            continue
        uq_seen.add(item)
        uq.append(item)

    uu_seen: set[str] = set()
    uu: List[str] = []
    for item in unknown_unqualified:
        if item in uu_seen:
            continue
        uu_seen.add(item)
        uu.append(item)

    return uq, uu


def validate_sql_schema_against_db_sql(sql: str) -> tuple[bool, List[str]]:
    """Validate SQL against db.sql-derived schema.

    Returns (is_valid, violations).
    """

    violations: List[str] = []
    if not (sql or "").strip():
        return False, ["Empty SQL"]

    schema = _load_db_schema_from_db_sql()
    cleaned_sql = _clean_sql(sql).replace("`", "").strip()

    if "?" in cleaned_sql:
        violations.append("Found parameter placeholder '?' (parameterized SQL)")
    if "in (;" in cleaned_sql.lower().replace("\n", " "):
        violations.append("Found broken IN list 'IN (;' (invalid SQL)")

    expression, parse_error = _parse_sql_ast(cleaned_sql)
    if expression is None:
        violations.append("SQL parse error (sqlglot): " + (parse_error or "unknown"))
        return False, violations

    referenced_tables, _ = _extract_tables_and_aliases_ast(expression)
    if referenced_tables:
        bad_tables = sorted([t for t in referenced_tables if t not in schema])
        if bad_tables:
            violations.append("Unknown tables: " + ", ".join(bad_tables))

    unknown_qualified, unknown_unqualified = _extract_unknown_columns_from_ast(
        expression,
        schema=schema,
    )

    if unknown_qualified:
        violations.append("Unknown qualified columns: " + ", ".join(unknown_qualified))

    if unknown_unqualified:
        violations.append("Unknown unqualified columns: " + ", ".join(unknown_unqualified))

    return (len(violations) == 0), violations


def _filter_allowed_columns_by_db_sql_schema(allowed_columns: Sequence[str]) -> List[str]:
    """Filter allowed columns to only those that exist in db.sql-derived schema.

    This prevents the SQL generator (and the 1x retry) from being allowed to
    use hallucinated columns like employee_data.survey_date.
    """

    schema = _load_db_schema_from_db_sql()
    filtered: List[str] = []
    seen: set[str] = set()

    for item in allowed_columns or []:
        col = (item or "").strip()
        if not col or "." not in col:
            continue
        table_raw, col_raw = col.split(".", 1)
        table = table_raw.strip().lower()
        column = col_raw.strip().lower()
        if not table or not column:
            continue
        if table in schema and column in schema.get(table, set()):
            key = f"{table}.{column}"
            if key not in seen:
                filtered.append(key)
                seen.add(key)

    return filtered


def _schema_guidance_for_unknown_qualified_columns(
    schema_violations: Sequence[str],
    *,
    selected_tables: Sequence[str],
) -> str:
    """Build a short hint for retry: where a missing column actually exists.

    Example: Unknown qualified columns: employee_data.survey_date
    -> hint that 'survey_date' exists in employee_engagement (if true).
    """

    schema = _load_db_schema_from_db_sql()
    selected = [str(t).strip().lower() for t in (selected_tables or []) if str(t).strip()]
    selected_set = set(selected)

    missing_cols: List[tuple[str, str]] = []
    for v in schema_violations or []:
        if not isinstance(v, str):
            continue
        m = re.search(r"unknown\s+qualified\s+columns\s*:\s*(.+)$", v, flags=re.IGNORECASE)
        if not m:
            continue
        tail = m.group(1).strip()
        for part in [p.strip() for p in tail.split(",") if p.strip()]:
            if "." not in part:
                continue
            bad_table_raw, bad_col_raw = part.split(".", 1)
            bad_table = bad_table_raw.strip().lower()
            bad_col = bad_col_raw.strip().lower()
            if bad_table and bad_col:
                missing_cols.append((bad_table, bad_col))

    hints: List[str] = []
    seen: set[tuple[str, str]] = set()
    for bad_table, bad_col in missing_cols:
        key = (bad_table, bad_col)
        if key in seen:
            continue
        seen.add(key)

        candidate_tables = [t for t in selected if t != bad_table and bad_col in schema.get(t, set())]
        # If it isn't in the selected tables, fall back to any schema table.
        if not candidate_tables:
            candidate_tables = [t for t, cols in schema.items() if bad_col in cols and t != bad_table]

        if candidate_tables:
            preview = ", ".join(candidate_tables[:5])
            suffix = " ..." if len(candidate_tables) > 5 else ""
            scope = "selected tables" if all(t in selected_set for t in candidate_tables[:1]) else "schema"
            hints.append(
                f"- Column '{bad_col}' is not in '{bad_table}'. It exists in {scope}: {preview}{suffix}."
            )

    return "\n".join(hints).strip()


def _schema_guidance_for_violations(
    schema_violations: Sequence[str],
    *,
    selected_tables: Sequence[str],
) -> str:
    """Build retry hints from violations using db.sql facts.

    Includes:
    - Unknown qualified columns: where the column actually exists (if any) + valid cols for table.
    - Unknown unqualified columns: list identifiers that must be removed/replaced.
    """

    schema = _load_db_schema_from_db_sql()
    selected = [str(t).strip().lower() for t in (selected_tables or []) if str(t).strip()]
    selected_set = set(selected)

    unknown_qualified: List[tuple[str, str]] = []
    unknown_unqualified: List[str] = []

    for v in schema_violations or []:
        if not isinstance(v, str):
            continue

        mq = re.search(r"unknown\s+qualified\s+columns\s*:\s*(.+)$", v, flags=re.IGNORECASE)
        if mq:
            tail = mq.group(1).strip()
            for part in [p.strip() for p in tail.split(",") if p.strip()]:
                if "." not in part:
                    continue
                bad_table_raw, bad_col_raw = part.split(".", 1)
                bad_table = bad_table_raw.strip().lower()
                bad_col = bad_col_raw.strip().lower()
                if bad_table and bad_col:
                    unknown_qualified.append((bad_table, bad_col))
            continue

        mu = re.search(r"unknown\s+unqualified\s+columns\s*:\s*(.+)$", v, flags=re.IGNORECASE)
        if mu:
            tail = mu.group(1).strip()
            for part in [p.strip() for p in tail.split(",") if p.strip()]:
                bad = part.strip().lower()
                if bad:
                    unknown_unqualified.append(bad)

    lines: List[str] = []

    # Qualified: show where the column exists + show valid cols for that table.
    seen_q: set[tuple[str, str]] = set()
    for bad_table, bad_col in unknown_qualified:
        key = (bad_table, bad_col)
        if key in seen_q:
            continue
        seen_q.add(key)

        if bad_table in schema:
            # Prefer tables in selected_tables.
            candidate_tables = [t for t in selected if t != bad_table and bad_col in schema.get(t, set())]
            if not candidate_tables:
                candidate_tables = [t for t, cols in schema.items() if bad_col in cols and t != bad_table]
            if candidate_tables:
                preview = ", ".join(candidate_tables[:5])
                suffix = " ..." if len(candidate_tables) > 5 else ""
                scope = "selected tables" if (candidate_tables[0] in selected_set) else "schema"
                lines.append(
                    f"- '{bad_table}.{bad_col}' is invalid. Column '{bad_col}' exists in {scope}: {preview}{suffix}."
                )

            valid_cols = sorted(list(schema.get(bad_table, set())))
            if valid_cols:
                col_preview = ", ".join(valid_cols[:30])
                col_suffix = " ..." if len(valid_cols) > 30 else ""
                lines.append(f"- Valid columns for table '{bad_table}' are: {col_preview}{col_suffix}.")
        else:
            # Unknown table already handled elsewhere; keep hint minimal.
            lines.append(f"- '{bad_table}.{bad_col}' is invalid (unknown table '{bad_table}').")

    # Unqualified: must remove/replace.
    if unknown_unqualified:
        uniq = []
        seen_u: set[str] = set()
        for x in unknown_unqualified:
            if x in seen_u:
                continue
            seen_u.add(x)
            uniq.append(x)
        lines.append(
            "- These identifiers are NOT valid columns (remove them or replace with valid table.column): "
            + ", ".join(uniq)
            + "."
        )

    return "\n".join(lines).strip()


def _canonical_alias_for_table(table: str) -> str:
    t = (table or "").strip().lower()
    if t == "employee_data":
        return "ed"
    if t == "employee_engagement":
        return "ee"
    if t == "training_and_development":
        return "td"
    if t == "recruitment_data":
        return "rd"
    # Fallback: first letters (stable, simple)
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", t) if p]
    if not parts:
        return "t"
    if len(parts) == 1:
        return parts[0][:2] if len(parts[0]) >= 2 else parts[0][0]
    return (parts[0][0] + parts[-1][0])[:2]


def _allowed_columns_by_table_block(allowed_columns: Sequence[str], selected_tables: Sequence[str]) -> str:
    """Format allowed columns grouped by table to reduce LLM table/column mixups."""

    selected = [str(t).strip().lower() for t in (selected_tables or []) if str(t).strip()]
    selected_set = set(selected)
    by_table: Dict[str, List[str]] = {t: [] for t in selected}
    seen: Dict[str, set[str]] = {t: set() for t in selected}

    for item in allowed_columns or []:
        col = (item or "").strip()
        if not col or "." not in col:
            continue
        table_raw, col_raw = col.split(".", 1)
        table = table_raw.strip().lower()
        column = col_raw.strip().lower()
        if not table or not column:
            continue
        if selected_set and table not in selected_set:
            continue
        if table not in by_table:
            by_table[table] = []
            seen[table] = set()
        if column not in seen[table]:
            by_table[table].append(column)
            seen[table].add(column)

    lines: List[str] = []
    for table in selected:
        cols = by_table.get(table, [])
        alias = _canonical_alias_for_table(table)
        if cols:
            preview = ", ".join(cols[:40])
            suffix = " ..." if len(cols) > 40 else ""
            lines.append(f"- {table} (use alias {alias}): {preview}{suffix}")
        else:
            lines.append(f"- {table} (use alias {alias}): (no allowed columns listed)")

    return "\n".join(lines).strip()


def _load_table_key_columns() -> Dict[str, Dict[str, List[str]]]:
    """Parse db.sql to obtain per-table PK columns and FK columns.

    Output: {table: {"pk": [...], "fk": [...], "fk_ref": [...]}}
    """

    global _key_cols_cache
    if _key_cols_cache is not None:
        return _key_cols_cache

    if not DB_SQL_PATH.exists():
        _key_cols_cache = {}
        return _key_cols_cache

    text = DB_SQL_PATH.read_text(encoding="utf-8", errors="ignore")
    create_re = re.compile(r"^\s*CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+`(?P<table>\w+)`\s*\(", re.IGNORECASE)
    end_re = re.compile(r"\)\s*ENGINE\s*=", re.IGNORECASE)
    pk_re = re.compile(r"PRIMARY\s+KEY\s*\((?P<cols>[^\)]+)\)", re.IGNORECASE)
    fk_re = re.compile(
        r"FOREIGN\s+KEY\s*\(`(?P<col>\w+)`\)\s+REFERENCES\s+`(?P<ref_table>\w+)`\s*\(`(?P<ref_col>\w+)`\)",
        re.IGNORECASE,
    )

    current_table: Optional[str] = None
    in_create = False
    out: Dict[str, Dict[str, List[str]]] = {}

    def _ensure(table: str) -> Dict[str, List[str]]:
        if table not in out:
            out[table] = {"pk": [], "fk": [], "fk_ref": []}
        return out[table]

    for line in text.splitlines():
        m = create_re.match(line)
        if m:
            current_table = m.group("table")
            in_create = True
            _ensure(current_table)
            continue

        if in_create and current_table:
            pk_m = pk_re.search(line)
            if pk_m:
                cols_raw = pk_m.group("cols")
                cols = re.findall(r"`(\w+)`", cols_raw)
                bucket = _ensure(current_table)
                for col in cols:
                    if col not in bucket["pk"]:
                        bucket["pk"].append(col)

            fk_m = fk_re.search(line)
            if fk_m:
                bucket = _ensure(current_table)
                col = fk_m.group("col")
                ref_table = fk_m.group("ref_table")
                ref_col = fk_m.group("ref_col")
                if col and col not in bucket["fk"]:
                    bucket["fk"].append(col)
                if ref_table and ref_col:
                    ref_bucket = _ensure(ref_table)
                    if ref_col not in ref_bucket["fk_ref"]:
                        ref_bucket["fk_ref"].append(ref_col)

            if end_re.search(line):
                current_table = None
                in_create = False

    _key_cols_cache = out
    return _key_cols_cache


def _augment_candidates_with_key_columns(
    candidates: Sequence[str],
    *,
    allowed_tables: Sequence[str],
    max_extra_per_table: int = 4,
) -> List[str]:
    """Add PK/FK key columns for allowed tables to the candidate list.

    This reduces join failures when retrieval misses join keys.
    Added columns must still exist in the schema (db.sql).
    """

    key_cols_map = _load_table_key_columns()
    existing = set([str(c).strip() for c in candidates if str(c).strip()])
    augmented = list(candidates)

    for table in allowed_tables:
        bucket = key_cols_map.get(table) or {}
        cols: List[str] = []
        for name in bucket.get("pk", [])[:max_extra_per_table]:
            cols.append(f"{table}.{name}")
        for name in bucket.get("fk", [])[:max_extra_per_table]:
            cols.append(f"{table}.{name}")
        for name in bucket.get("fk_ref", [])[:max_extra_per_table]:
            cols.append(f"{table}.{name}")

        for col in cols:
            if col not in existing:
                augmented.append(col)
                existing.add(col)

    return augmented


def _join_pairs_for_tables(tables: Sequence[str]) -> List[tuple[str, str]]:
    """Return joinable column pairs (lhs, rhs) for the selected tables."""

    table_set = {str(t).strip() for t in tables if str(t).strip()}
    pairs: List[tuple[str, str]] = []
    for rel in _load_fk_relations():
        child = rel.get("table")
        parent = rel.get("ref_table")
        if not child or not parent:
            continue
        if child in table_set and parent in table_set:
            lhs = f"{child}.{rel.get('column')}"
            rhs = f"{parent}.{rel.get('ref_column')}"
            pairs.append((lhs, rhs))
            pairs.append((rhs, lhs))
    # de-dup preserve order
    seen = set()
    out: List[tuple[str, str]] = []
    for lhs, rhs in pairs:
        key = (lhs, rhs)
        if key in seen:
            continue
        seen.add(key)
        out.append((lhs, rhs))
    return out


def _join_relations_block(tables: Sequence[str]) -> str:
    pairs = _join_pairs_for_tables(tables)
    if not pairs:
        return "(no foreign-key joins available)"
    lines = [f"- {lhs} = {rhs}" for lhs, rhs in pairs]
    return "\n".join(lines)


def _columns_referenced_by_reasoning_trace(trace: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(trace, dict):
        return []

    referenced: List[str] = []

    filters = trace.get("filters")
    if isinstance(filters, list):
        for item in filters:
            if isinstance(item, dict):
                col = str(item.get("column") or "").strip()
                if col and "." in col:
                    referenced.append(col)

    aggs = trace.get("aggregations")
    if isinstance(aggs, list):
        for item in aggs:
            if not isinstance(item, dict):
                continue
            col = str(item.get("column") or "").strip()
            if col and col != "*" and "." in col:
                referenced.append(col)

    group_by = trace.get("group_by")
    if isinstance(group_by, list):
        for item in group_by:
            col = str(item).strip()
            if col and "." in col:
                referenced.append(col)

    order_by = trace.get("order_by")
    if isinstance(order_by, list):
        for item in order_by:
            if isinstance(item, dict):
                col = str(item.get("column") or "").strip()
                if col and "." in col:
                    referenced.append(col)
            elif isinstance(item, str):
                col = item.strip()
                if col and "." in col:
                    referenced.append(col)

    # de-dup preserve order
    seen = set()
    out: List[str] = []
    for col in referenced:
        if col in seen:
            continue
        seen.add(col)
        out.append(col)
    return out

 

# =========================
# 4. Schema helpers
# =========================
def _load_schema_description() -> Dict[str, Any]:
    global _schema_cache
    if _schema_cache is not None:
        return _schema_cache
    data: Dict[str, Any] = {}
    if SCHEMA_DESC_DIR.exists():
        for json_file in SCHEMA_DESC_DIR.glob("*.json"):
            try:
                content = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            table_name = content.get("table_name")
            columns = content.get("columns", [])
            col_map = {
                col.get("name"): {
                    "type": col.get("type"),
                    "description": col.get("description"),
                    "example": col.get("example"),
                }
                for col in columns
            }
            data[table_name] = {
                "table_description": content.get("description"),
                "columns": col_map,
            }
    _schema_cache = data
    return data


def build_column_metadata(candidates: List[str]) -> List[Dict[str, Any]]:
    schema = _load_schema_description()
    metadata = []
    for col in candidates:
        if "." not in col:
            continue
        table, column = col.split(".", 1)
        meta = schema.get(table, {}).get("columns", {}).get(column, {})
        if meta:
            metadata.append(
                {
                    "name": col,
                    "type": meta.get("type"),
                    "description": meta.get("description"),
                    "example": meta.get("example"),
                }
            )
        else:
            metadata.append({"name": col})
    return metadata


# =========================
# 7. Vector store scoring
# =========================
def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-8
    return float(vec_a @ vec_b) / denom


def _score_tables_with_vector_store(
    query: str,
    mod,
    tables_doc: List[Dict[str, Any]],
    columns_doc: List[Dict[str, Any]],
    vector_store: VectorStoreArtifacts,
    top_k: int,
    top_k_tables: int,
    restrict_to_top_tables: bool,
) -> List[str]:
    # =========================================================================
    # [OPT] Batch cosine similarity: mengganti loop O(n) dengan matrix ops NumPy.
    # Speedup 5-20x tergantung ukuran koleksi kolom/tabel.
    # =========================================================================
    query_emb = mod.embed_text([query], mod.tokenizer, mod.model)[0]
    q_norm = float(np.linalg.norm(query_emb)) + 1e-8
    table_index = {meta["table"]: idx for idx, meta in enumerate(vector_store.tables_meta)}

    # ── Table scoring (batch) ────────────────────────────────────────────
    tbl_names: List[str] = []
    tbl_emb_rows: List[np.ndarray] = []
    for table in tables_doc:
        idx = table_index.get(table["table"])
        if idx is not None:
            tbl_names.append(table["table"])
            tbl_emb_rows.append(vector_store.table_embeddings[idx])

    allowed_tables: set = set()
    if tbl_names:
        tbl_matrix = np.stack(tbl_emb_rows, axis=0)           # (N_tbl, D)
        tbl_norms = np.linalg.norm(tbl_matrix, axis=1) + 1e-8
        tbl_scores_arr = (tbl_matrix @ query_emb) / (tbl_norms * q_norm)
        top_tbl_idx = np.argsort(tbl_scores_arr)[::-1][:top_k_tables]
        allowed_tables = {tbl_names[i] for i in top_tbl_idx}

    # ── Column scoring (batch) ───────────────────────────────────────────
    col_meta_idx = {(m["table"], m["column"]): i for i, m in enumerate(vector_store.columns_meta)}
    col_keys: List[tuple] = []
    col_emb_list: List[np.ndarray] = []
    for column in columns_doc:
        if restrict_to_top_tables and column["table"] not in allowed_tables:
            continue
        idx = col_meta_idx.get((column["table"], column["column"]))
        if idx is None:
            continue
        col_keys.append((column["table"], column["column"]))
        col_emb_list.append(vector_store.column_embeddings[idx])

    if not col_keys:
        return []
    col_matrix = np.stack(col_emb_list, axis=0)               # (N_col, D)
    col_norms = np.linalg.norm(col_matrix, axis=1) + 1e-8
    col_scores_arr = (col_matrix @ query_emb) / (col_norms * q_norm)
    top_col_idx = np.argsort(col_scores_arr)[::-1][:top_k]
    return [f"{col_keys[i][0]}.{col_keys[i][1]}" for i in top_col_idx]


# =========================
# 9. SPLADE candidate retrieval
# =========================
def get_splade_candidates(
    query: str,
    top_k: int = 10,
    top_k_tables: int = 5,
    restrict_to_top_tables: bool = False,
    splade_use_desc: bool = True,
    splade_include_table_desc_in_col: bool = True,
    llm_table_preselect: bool = True,
    use_vector_store: bool = True,
) -> List[str]:
    """Return relevant schema columns for a natural language query."""

    global _last_preselected_tables

    mod = _load_splade_module()
    tables_doc, columns_doc = _load_schema_documents(mod, splade_use_desc, splade_include_table_desc_in_col)
    vector_store = _load_vector_store(mod) if use_vector_store else None

    # We still keep a retrieval-based table shortlist to reduce cross-table bleed.
    _last_preselected_tables = None

    if vector_store is not None:
        # [OPT] Batch cosine similarity untuk table shortlist (ganti loop dengan matrix op)
        query_emb = mod.embed_text([query], mod.tokenizer, mod.model)[0]
        q_norm_gs = float(np.linalg.norm(query_emb)) + 1e-8
        table_index = {meta["table"]: idx for idx, meta in enumerate(vector_store.tables_meta)}

        tbl_names_gs: List[str] = []
        tbl_emb_rows_gs: List[np.ndarray] = []
        for table in tables_doc:
            idx = table_index.get(table["table"])
            if idx is not None:
                tbl_names_gs.append(table["table"])
                tbl_emb_rows_gs.append(vector_store.table_embeddings[idx])

        if tbl_names_gs:
            tbl_matrix_gs = np.stack(tbl_emb_rows_gs, axis=0)
            tbl_norms_gs = np.linalg.norm(tbl_matrix_gs, axis=1) + 1e-8
            tbl_scores_arr_gs = (tbl_matrix_gs @ query_emb) / (tbl_norms_gs * q_norm_gs)
            top_tbl_idx_gs = np.argsort(tbl_scores_arr_gs)[::-1][:top_k_tables]
            _last_preselected_tables = [tbl_names_gs[i] for i in top_tbl_idx_gs]
        else:
            _last_preselected_tables = []

        return _score_tables_with_vector_store(
            query,
            mod,
            tables_doc,
            columns_doc,
            vector_store,
            top_k,
            top_k_tables,
            restrict_to_top_tables,
        )

    result = mod.search_schema(
        query,
        tables_doc,
        columns_doc,
        top_k=top_k,
        top_k_tables=top_k_tables,
        top_k_columns=top_k,
        restrict_to_top_tables=restrict_to_top_tables,
    )
    return [f"{item['table']}.{item['column']}" for item in result["relevant_columns"]]


# ===========================================
# BLOK 3: CHAIN OF THOUGHT (QUERY EXECUTION)
# Query User -> LLM Fine Tuned -> Query Understanding -> Schema Linking
# -> Value Retrieval Execution -> Answer ↔ Validation
# ===========================================

# -------------------------------
# Query Understanding Utilities
# (Query User -> Query Understanding)
# -------------------------------
def _collect_candidate_tables(candidates: Iterable[str]) -> List[str]:
    seen = set()
    ordered_tables: List[str] = []
    for candidate in candidates:
        if "." not in candidate:
            continue
        table = candidate.split(".", 1)[0]
        if table and table not in seen:
            ordered_tables.append(table)
            seen.add(table)
    return ordered_tables


def _format_mapping_block(use_static_rules: bool) -> str:
    # Mapping block berbasis rule sudah tidak digunakan (no-op).
    return ""


def _format_column_descriptions(metadata: Sequence[Dict[str, Any]], include_desc: bool) -> str:
    if not include_desc or not metadata:
        return "(deskripsi tidak disertakan)"
    lines = []
    for meta in metadata:
        parts = [meta["name"]]
        if meta.get("type"):
            parts.append(f"tipe={meta['type']}")
        if meta.get("description"):
            description = meta["description"].strip().replace("\n", " ")
            if len(description) > 140:
                description = description[:137] + "..."
            parts.append(description)
        if meta.get("example"):
            example = str(meta["example"]).strip()
            if len(example) > 50:
                example = example[:47] + "..."
            parts.append(f"contoh={example}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _log_prompt_context(payload: Dict[str, Any]) -> None:
    # Logging disabled: keep as no-op to avoid writing artifacts to disk.
    return


def _build_reasoning_prompt(
    *,
    query: str,
    limit: int,
    allowed_tables: Sequence[str],
    candidates_str: str,
    desc_block: str,
    table_desc_block: str,
    join_relations_block: str,
    feedback: str = "",
) -> str:
    allowed_tables_str = ", ".join([str(t).strip() for t in allowed_tables if str(t).strip()])
    feedback_block = f"\nFeedback for correction:\n{feedback}\n" if feedback.strip() else ""

    return f"""
You are a precise Text-to-SQL planner for an HR database.
Your job: analyze the user query step-by-step, then output ONE structured JSON reasoning trace.

DATABASE SCHEMA (memorize -- never hallucinate columns):
- employee_data: emp_id(PK), first_name, last_name, gender_code('Female'/'Male'), state, division, business_unit, department_type, job_function_description, supervisor, pay_zone, performance_score, current_employee_rating, employee_status('Active'/'Terminated'), employee_type('FTE'/'Contract'), termination_type('Resignation'/'Involuntary'/'Unk'), exit_date, start_date, dob, title, ad_email, marital_desc
- employee_engagement: id(PK), employee_id(FK), survey_date, engagement_score, satisfaction_score, work_life_balance_score
- training_and_development: id(PK), employee_id(FK), training_program_name, training_date, training_cost, training_duration_days, training_outcome, trainer, location
- recruitment_data: applicant_id(PK), first_name, last_name, email, state, job_title, desired_salary, years_of_experience, education_level, application_date, status

JOIN KEYS: emp_id(employee_data) = employee_id(other tables)

CRITICAL COLUMN OWNERSHIP:
- current_employee_rating -> employee_data ONLY (NOT employee_engagement)
- engagement_score, satisfaction_score, work_life_balance_score -> employee_engagement ONLY
- training_cost, trainer, training_duration_days, training_outcome, training_program_name -> training_and_development ONLY
- gender_code -> employee_data ('Female'/'Male', NOT race_desc)
- termination_type -> employee_data ('Resignation'/'Involuntary'/'Unk', NOT employee_status)
- supervisor -> employee_data ONLY

ALLOWED TABLES: {allowed_tables_str}

CANDIDATE COLUMNS (select ONLY from this list):
{candidates_str}

TABLE DESCRIPTIONS:
{table_desc_block}

COLUMN DESCRIPTIONS:
{desc_block}

JOIN RELATIONSHIPS:
{join_relations_block or '(none)'}

---
MANDATORY 5-STEP CHAIN-OF-THOUGHT REASONING:
Write all reasoning inside "reasoning_steps" following these 5 steps before setting any boolean:

STEP 1 -- What does the query want?
  - What to SELECT: columns, counts, averages, sums, min, max?
  - Any DISTINCT? ORDER BY? LIMIT? GROUP BY?
  - Map natural language to DB values:
    "resigned" -> termination_type='Resignation'
    "involuntary termination" -> termination_type='Involuntary'
    "female/male" -> gender_code='Female'/'Male'
    "active" -> employee_status='Active'

STEP 2 -- Which tables are needed?
  Rule A: If ALL columns needed are in ONE table -> single table, join_needed=false.
  Rule B: If columns come from TWO tables simultaneously AND you need to show columns from both -> JOIN, join_needed=true.
  Rule C: "employees who attended/trained by/completed program X" -> IN subquery (NOT a JOIN) -> join_needed=false.
  Rule D: 'trainer' is a COLUMN in training_and_development -- do NOT join employee_data to get trainer names.
  Rule E: 'department_type' is a COLUMN in employee_data -- do NOT use recruitment_data for department.
  Rule F: If the query asks for IDs from a training context ("employee IDs who attended..."), use training_and_development.employee_id directly -- no need to join employee_data.
  Rule G: When GROUP BY + HAVING uses only one table's columns -> single table, join_needed=false even if result seems related to employees.

STEP 3 -- Which exact columns to select?
  For COUNT: always pick the id/PK column (id, emp_id, applicant_id) -- NOT the column being grouped.
  For GROUP BY: the grouped column MUST be in selected_columns.
  For DISTINCT: note to use SELECT DISTINCT keyword (not GROUP BY).
  For HAVING vs WHERE:
    WHERE = filter individual ROWS before grouping (e.g., WHERE training_cost > 500 filters each row).
    HAVING = filter GROUPS after aggregation (e.g., HAVING SUM(training_cost) > 500 filters whole groups).
    "whose total X exceeds Y" -> HAVING SUM(col) > Y (NOT WHERE col > Y).
    "departments with more than N employees" -> HAVING COUNT(emp_id) > N.
  For MAX/MIN in SELECT vs subquery:
    "show the maximum X" -> SELECT MAX(col) -- this is just aggregation in SELECT, NOT a subquery.
    "whose X equals the maximum" -> WHERE col=(SELECT MAX(col) FROM tbl) -- this IS a subquery.
  Pick ONLY the columns the query actually asks for -- no extras.

STEP 4 -- Is a subquery required?
  a) "same X as [person/entity]" -> correlated_lookup: WHERE col=(SELECT col FROM tbl WHERE name='X')
  b) "above/below/higher/lower than the average" -> scalar_comparison: WHERE col OP (SELECT AVG(col) FROM tbl)
  c) "whose X equals the maximum/minimum recorded" -> scalar_comparison: WHERE col=(SELECT MAX/MIN(col) FROM tbl)
  d) "employees who attended / trained by / completed [specific program or trainer]" -> in_subquery: WHERE emp_id IN (SELECT employee_id FROM training_and_development WHERE ...)
  e) "which groups/divisions have average X higher than the overall average" -> having_subquery
  f) HAVING with a NUMERIC LITERAL (>10, >3, >50) -> NOT a subquery -> nested_needed=false, advanced_aggregation_needed=true
  g) "show maximum X" in SELECT alongside GROUP BY -> NOT a subquery, just SELECT MAX(col) -- nested_needed=false.

STEP 5 -- Final decision:
  [] join_needed: true only if columns span 2+ tables AND it is NOT an in_subquery pattern
  [] nested_needed: true if any of (a/b/c/d/e) in step 4 applies
  [] nested_pattern: "none"/"scalar_comparison"/"in_subquery"/"correlated_lookup"/"having_subquery"
  [] advanced_aggregation_needed: true if HAVING clause is needed

---
FEW-SHOT EXAMPLES:

Example 1 (Easy -- single table, value mapping):
Query: List first and last names of employees who resigned, sorted by start date.
{{{{
  "reasoning_steps": "S1:want first_name,last_name,ORDER BY start_date; resigned->termination_type='Resignation'(NOT employee_status). S2:all in employee_data(single). S3:first_name,last_name,start_date,termination_type. S4:no subquery. S5:join=F,nested=F,agg=F.",
  "intent": "Resigned employees ordered by start date",
  "required_tables": ["employee_data"],
  "selected_columns": ["employee_data.first_name", "employee_data.last_name", "employee_data.start_date", "employee_data.termination_type"],
  "join_needed": false, "nested_needed": false, "advanced_aggregation_needed": false, "nested_pattern": "none"
}}}}

Example 2 (Medium -- JOIN, cross-table columns):
Query: Show first name and satisfaction score for employees with engagement score of 5.
{{{{
  "reasoning_steps": "S1:want first_name+satisfaction_score WHERE engagement_score=5. S2:first_name in employee_data,satisfaction_score+engagement_score in employee_engagement->JOIN on emp_id=employee_id. S3:first_name,satisfaction_score,engagement_score,emp_id,employee_id. S4:no subquery. S5:join=T,nested=F,agg=F.",
  "intent": "Employees with engagement_score=5 and satisfaction scores",
  "required_tables": ["employee_data", "employee_engagement"],
  "selected_columns": ["employee_data.first_name", "employee_engagement.satisfaction_score", "employee_engagement.engagement_score", "employee_data.emp_id", "employee_engagement.employee_id"],
  "join_needed": true, "nested_needed": false, "advanced_aggregation_needed": false, "nested_pattern": "none"
}}}}

Example 3 (Hard -- HAVING literal, named-column GROUP BY, no JOIN):
Query: List supervisors who manage more than 10 employees, in alphabetical order.
{{{{
  "reasoning_steps": "S1:want supervisor,COUNT,HAVING COUNT>10,ORDER BY. S2:RuleD/G:supervisor/trainer/department_type are COLUMNs in their table->single table,NO JOIN to other tables. S3:supervisor(GROUP+SELECT),emp_id(COUNT). S4:literal 10->HAVING,NOT subquery;'total X exceeds Y'->HAVING SUM,NOT WHERE. S5:join=F,nested=F,agg=T.",
  "intent": "Supervisors managing more than 10 employees",
  "required_tables": ["employee_data"],
  "selected_columns": ["employee_data.supervisor", "employee_data.emp_id"],
  "join_needed": false, "nested_needed": false, "advanced_aggregation_needed": true, "nested_pattern": "none"
}}}}

Example 4 (Extra -- IN subquery, NOT JOIN):
Query: Show first and last names of employees who attended 'Leadership Training'.
{{{{
  "reasoning_steps": "S1:want first_name,last_name WHERE attended specific training. S2:'attended program X'->in_subquery,NOT JOIN. S3:first_name,last_name,emp_id(outer);employee_id,training_program_name(inner). S4:nested=T,pattern=in_subquery. S5:join=F,nested=T,agg=F.",
  "intent": "Employees who attended Leadership Training",
  "required_tables": ["employee_data", "training_and_development"],
  "selected_columns": ["employee_data.first_name", "employee_data.last_name", "employee_data.emp_id", "training_and_development.employee_id", "training_and_development.training_program_name"],
  "join_needed": false, "nested_needed": true, "advanced_aggregation_needed": false, "nested_pattern": "in_subquery"
}}}}

Example 5 (Extra -- scalar_comparison subquery):
Query: Find employees whose current rating is higher than the company average.
{{{{
  "reasoning_steps": "S1:want emp_id WHERE current_employee_rating>company average. S2:employee_data only,self-compare. S3:emp_id,current_employee_rating. S4:'higher than average'->scalar_comparison:WHERE col>(SELECT AVG(col) FROM tbl). S5:join=F,nested=T,agg=F,pattern=scalar_comparison.",
  "intent": "Employees with above-average current rating",
  "required_tables": ["employee_data"],
  "selected_columns": ["employee_data.emp_id", "employee_data.current_employee_rating"],
  "join_needed": false, "nested_needed": true, "advanced_aggregation_needed": false, "nested_pattern": "scalar_comparison"
}}}}

Example 6 (Extra -- correlated_lookup):
Query: Show first and last names of employees in the same pay zone as 'Edward TRUE'.
{{{{
  "reasoning_steps": "S1:want first_name,last_name WHERE pay_zone=Edward TRUE's zone. S2:employee_data only,self-lookup. S3:first_name,last_name,pay_zone. S4:'same X as person'->correlated_lookup:WHERE pay_zone=(SELECT pay_zone FROM employee_data WHERE name='X'). S5:join=F,nested=T,agg=F,pattern=correlated_lookup.",
  "intent": "Employees sharing pay zone with Edward TRUE",
  "required_tables": ["employee_data"],
  "selected_columns": ["employee_data.first_name", "employee_data.last_name", "employee_data.pay_zone"],
  "join_needed": false, "nested_needed": true, "advanced_aggregation_needed": false, "nested_pattern": "correlated_lookup"
}}}}
---
{feedback_block}
USER QUERY:
{query}

Be concise (S1/S2/S3/S4/S5 format). Output ONE JSON object only.
"""


# -------------------------------------------------------
# Heuristic nested-query pattern detector
# -------------------------------------------------------
_NESTED_PATTERNS: List[tuple[re.Pattern, str]] = [
    # "same X as [person]" - correlated lookup
    (re.compile(r"\bsame\b.+\bas\b", re.IGNORECASE), "correlated_lookup"),
    # "more/less/higher/lower ... than [applicant/employee N / 'Name']" - scalar comparison
    (re.compile(r"\b(more|less|higher|lower|greater|fewer)\b.+\bthan\b.+\b(employee|applicant|person|user)\b", re.IGNORECASE), "scalar_comparison"),
    (re.compile(r"\b(more|less|higher|lower|greater|fewer)\s+(experience|salary|rating|score|cost|duration)\b.+\bthan\b", re.IGNORECASE), "scalar_comparison"),
    # "above/below average" - scalar comparison
    (re.compile(r"\b(above|below|higher than|lower than|exceeds?)\b.+\baverage\b", re.IGNORECASE), "scalar_comparison"),
    (re.compile(r"\baverage\b.+\b(above|below|higher|lower|exceed)\b", re.IGNORECASE), "scalar_comparison"),
    # "whose X equals the maximum/minimum" - scalar comparison
    (re.compile(r"\b(equals?|equal to|is exactly|matches?|is)\s+the\s+(maximum|minimum|max|min|lowest|highest)\b", re.IGNORECASE), "scalar_comparison"),
    (re.compile(r"\b(maximum|minimum|highest|lowest|max|min)\b.+\b(recorded|training|cost|duration|score|rating|salary)\b", re.IGNORECASE), "scalar_comparison"),
    # "who attended / trained by / worked in [place] / took a training in" - IN subquery
    (re.compile(r"\b(who|whose|employees who)\b.+\b(attended|trained by|trained|completed|took a training|work(ed)? in|are in)\b", re.IGNORECASE), "in_subquery"),
    # "which groups/departments have average X higher than overall average" - HAVING subquery
    (re.compile(r"\b(which|what)\b.+\b(department|group|division|state|business unit)\b.+\b(average|avg)\b.+\b(higher|above|greater|more|lower|below|less)\b", re.IGNORECASE), "having_subquery"),
    (re.compile(r"\b(average|avg)\b.+\b(higher|lower|greater|less)\b.+\b(than|overall|company|all)\b", re.IGNORECASE), "having_subquery"),
]


# =========================================================================
# [THESIS CORE COMPONENT: Heuristic Override & Regex Detection]
# Pendekatan aturan (rule-based) untuk mencegah halusinasi JOIN dan secara
# otomatis mendeteksi kebutuhan subquery yang sering luput oleh LLM.
# =========================================================================
def _infer_nested_from_query(query: str) -> tuple[bool, str]:
    """Heuristic: detect if query likely requires a subquery and which pattern.

    Returns (nested_needed: bool, nested_pattern: str).
    """
    q = (query or "").strip()
    for pattern, nested_pattern in _NESTED_PATTERNS:
        if pattern.search(q):
            return True, nested_pattern
    return False, "none"

def _normalize_reasoning_trace(
    trace: Dict[str, Any],
    *,
    candidates: Sequence[str],
    candidate_tables: Sequence[str],
    limit: int,
    query: str = "",
) -> Dict[str, Any]:
    candidate_map = {str(c).strip().lower(): str(c).strip() for c in (candidates or []) if str(c).strip()}
    table_map = {str(t).strip().lower(): str(t).strip() for t in (candidate_tables or []) if str(t).strip()}

    selected_columns = [candidate_map.get(str(col).strip().lower(), "") for col in trace.get("selected_columns", [])]
    selected_columns = [c for c in selected_columns if c]

    required_tables = [table_map.get(str(tbl).strip().lower(), "") for tbl in trace.get("required_tables", [])]
    required_tables = [t for t in required_tables if t]

    sanitized = {
        "reasoning_steps": str(trace.get("reasoning_steps") or "").strip(),
        "intent": str(trace.get("intent") or "").strip(),
        "required_tables": required_tables,
        "selected_columns": selected_columns,
        "join_needed": trace.get("join_needed"),
        "nested_needed": trace.get("nested_needed"),
        "nested_pattern": str(trace.get("nested_pattern") or "none").strip(),
        "advanced_aggregation_needed": trace.get("advanced_aggregation_needed"),
        "filters": [],
        "aggregations": [],
        "group_by": [],
        "order_by": [],
        "notes": ""
    }

    if not sanitized["selected_columns"] and candidates:
        sanitized["selected_columns"] = list(candidates[: max(1, min(limit, len(candidates)))])

    selected_tables = _tables_from_columns(sanitized["selected_columns"])
    if not sanitized["required_tables"]:
        sanitized["required_tables"] = selected_tables

    # ==========================================
    # HEURISTIC OVERRIDE: Deteksi Nested Query
    # Jika LLM tidak mendeteksi nested_needed=true padahal pola bahasa query
    # menunjukkan subquery diperlukan, override berdasarkan heuristic.
    # ==========================================
    trace_pattern = sanitized["nested_pattern"]
    heuristic_nested, heuristic_pattern = _infer_nested_from_query(query)

    if trace_pattern and trace_pattern != "none":
        # LLM sudah mendeteksi pola nested - pakai hasilnya.
        sanitized["nested_needed"] = True
    elif heuristic_nested and not sanitized.get("nested_needed"):
        # Heuristic mendeteksi pola nested tapi LLM tidak - override.
        sanitized["nested_needed"] = True
        sanitized["nested_pattern"] = heuristic_pattern
    elif sanitized["nested_needed"] is None:
        sanitized["nested_needed"] = False

    # ==========================================
    # SILENT OVERRIDE: Mencegah Halusinasi JOIN
    # ==========================================
    actual_table_count = len(set(selected_tables))
    if actual_table_count <= 1:
        # Jika kolom yang dipilih hanya dari 1 tabel, PAKSA no-join, abaikan tebakan LLM.
        sanitized["join_needed"] = False
        sanitized["required_tables"] = list(set(selected_tables))
    else:
        if sanitized["join_needed"] is None:
            sanitized["join_needed"] = True

    return sanitized

def _validate_reasoning_trace(
    trace: Dict[str, Any],
    *,
    candidates: Sequence[str],
    allowed_tables: Sequence[str],
    limit: int,
) -> List[str]:
    """Return a list of constraint violations; empty means valid."""

    violations: List[str] = []
    candidate_set = set(candidates)

    selected_columns = trace.get("selected_columns")
    if not isinstance(selected_columns, list) or not selected_columns:
        violations.append("selected_columns missing or not a list")
        selected_columns_list: List[str] = []
    else:
        selected_columns_list = [str(c).strip() for c in selected_columns if str(c).strip()]

    invalid_cols = [c for c in selected_columns_list if c not in candidate_set]
    if invalid_cols:
        violations.append("selected_columns contains non-candidate items: " + ", ".join(invalid_cols[:10]))

    required_tables = trace.get("required_tables")
    if not isinstance(required_tables, list) or not required_tables:
        violations.append("required_tables missing or not a list")
        required_tables_list: List[str] = []
    else:
        required_tables_list = [str(t).strip() for t in required_tables if str(t).strip()]

    tables_from_cols = _tables_from_columns(selected_columns_list)
    missing_tbls = [t for t in tables_from_cols if t not in required_tables_list]
    extra_tbls = [t for t in required_tables_list if t not in tables_from_cols]
    if missing_tbls:
        violations.append("required_tables missing tables from selected_columns: " + ", ".join(missing_tbls))
    if extra_tbls:
        violations.append("required_tables includes unused tables: " + ", ".join(extra_tbls))

    join_needed = trace.get("join_needed")
    if not isinstance(join_needed, bool):
        violations.append("join_needed missing or not boolean")
    else:
        multi_table = len(set(tables_from_cols)) > 1
        if multi_table and join_needed is False:
            violations.append("multiple tables but join_needed=false")
        if (not multi_table) and join_needed is True:
            violations.append("single table but join_needed=true")

    if trace.get("nested_needed") is not None and not isinstance(trace.get("nested_needed"), bool):
        violations.append("nested_needed must be a boolean if provided")
    if trace.get("advanced_aggregation_needed") is not None and not isinstance(trace.get("advanced_aggregation_needed"), bool):
        violations.append("advanced_aggregation_needed must be a boolean if provided")

    return violations


def _format_step_trace_for_terminal(
    query: str,
    reasoning_trace: Optional[Dict[str, Any]],
    sql_final: str,
) -> str:
    """Format a terminal-friendly trace similar to the example requested by the user.

    Note: This is a structured trace derived from explicit intermediate representation
    (reasoning_trace JSON), not a raw internal chain-of-thought.
    """
    trace = reasoning_trace if isinstance(reasoning_trace, dict) else {}

    intent = str(trace.get("intent") or "").strip()
    if not intent:
        intent = query.strip()

    required_tables = trace.get("required_tables")
    if not isinstance(required_tables, list):
        required_tables = []
    required_tables_str = ", ".join([str(t).strip() for t in required_tables if str(t).strip()])

    selected_columns = trace.get("selected_columns")
    if not isinstance(selected_columns, list):
        selected_columns = []
    selected_columns_clean = [str(c).strip() for c in selected_columns if str(c).strip()]
    columns_preview = ", ".join(selected_columns_clean[:6])
    if len(selected_columns_clean) > 6:
        columns_preview += " ..."

    join_needed = trace.get("join_needed")
    join_text = "Join needed" if bool(join_needed) else "No join needed"
    nested_needed = trace.get("nested_needed")
    nested_text = "Nested query required" if bool(nested_needed) else "No nested query"
    adv_agg = trace.get("advanced_aggregation_needed")
    adv_agg_text = "Advanced aggregation required" if bool(adv_agg) else "Standard aggregation"

    filters = trace.get("filters")
    if not isinstance(filters, list):
        filters = []
    filter_parts: List[str] = []
    for item in filters:
        if not isinstance(item, dict):
            continue
        col = str(item.get("column") or "").strip()
        op = str(item.get("op") or "").strip()
        val = item.get("value")
        if val is None:
            val_str = "NULL"
        elif isinstance(val, str):
            val_str = f"'{val}'"
        else:
            val_str = str(val)
        if col and op:
            filter_parts.append(f"{col} {op} {val_str}")

    aggs = trace.get("aggregations")
    if not isinstance(aggs, list):
        aggs = []
    agg_parts: List[str] = []
    for item in aggs:
        if not isinstance(item, dict):
            continue
        func = str(item.get("func") or "").strip()
        col = str(item.get("column") or "").strip()
        alias = str(item.get("alias") or "").strip()
        if func and col:
            text = f"{func}({col})"
            if alias:
                text += f" AS {alias}"
            agg_parts.append(text)

    group_by = trace.get("group_by")
    if not isinstance(group_by, list):
        group_by = []
    group_by_clean = [str(c).strip() for c in group_by if str(c).strip()]

    step3_bits: List[str] = []
    if filter_parts:
        step3_bits.append("filters: " + "; ".join(filter_parts))
    if agg_parts:
        step3_bits.append("aggregations: " + "; ".join(agg_parts))
    if group_by_clean:
        step3_bits.append("group by: " + ", ".join(group_by_clean))
    if not step3_bits:
        step3_bits.append("Select columns and constraints from schema")

    lines: List[str] = []
    lines.append("[Reasoning Trace] (column/table planning)")
    lines.append("[Thinking...] Understanding what the user wants...")
    lines.append(f"[Step 1] {intent}")
    lines.append("")
    lines.append("[Thinking...] Looking for relevant tables...")
    lines.append(f"[Step 2] {required_tables_str or '(tables not specified)'}")
    lines.append("")
    lines.append("[Selected Columns]")
    lines.append(columns_preview or "(columns not specified)")
    lines.append("")
    lines.append("[Thinking...] Identifying filters and columns...")
    lines.append(f"[Step 3] {' | '.join(step3_bits)}")
    lines.append("")
    lines.append("[Thinking...] Join and query structure decision...")
    lines.append(f"[Step 4] {join_text} | {nested_text} | {adv_agg_text}")
    return "\n".join(lines)


def _step_trace_messages(
    query: str,
    reasoning_trace: Optional[Dict[str, Any]],
    sql_final: str,
    *,
    skip_intro: bool = False,
) -> List[str]:
    """Return step-by-step messages (each element printed separately)."""

    lines = _format_step_trace_for_terminal(query, reasoning_trace, sql_final).splitlines()
    if skip_intro and lines:
        # Skip the first line (job header) and the next thinking line,
        # when the caller already printed an initial Thinking message.
        while lines and (
            lines[0].startswith("[Reasoning Trace]")
            or lines[0].startswith("[Thinking...] Understanding")
        ):
            lines = lines[1:]
    return lines


def _build_reasoning_trace(
    query: str,
    *,
    candidates: Sequence[str],
    desc_block: str,
    table_desc_block: str,
    allowed_tables: Sequence[str],
    limit: int,
    max_tokens: int,
) -> tuple[Optional[Dict[str, Any]], str]:
    candidates_str = "\n".join(candidates)
    allowed_tables_clean = [str(t).strip() for t in allowed_tables if str(t).strip()]
    join_relations_block = _join_relations_block(allowed_tables_clean)

    reasoning_prompt = _build_reasoning_prompt(
        query=query,
        limit=limit,
        allowed_tables=allowed_tables_clean,
        candidates_str=candidates_str,
        desc_block=desc_block,
        table_desc_block=table_desc_block,
        join_relations_block=join_relations_block,
    )

    last_raw = ""
    feedback = ""
    grammar = _get_reasoning_grammar(
        candidates=candidates,
        allowed_tables=allowed_tables_clean,
        limit=limit,
    )

    for attempt in range(3):
        prompt = reasoning_prompt if attempt == 0 else _build_reasoning_prompt(
            query=query,
            limit=limit,
            allowed_tables=allowed_tables_clean,
            candidates_str=candidates_str,
            desc_block=desc_block,
            table_desc_block=table_desc_block,
            join_relations_block=join_relations_block,
            feedback=feedback,
        )
        raw = _stream_llm_text(
            prompt,
            max_tokens=max_tokens,
            grammar=grammar,
            repeat_penalty=1.1,
            interrupt_message="\n[Interrupted] Memotong generasi LLM (reasoning trace).",
        )
        last_raw = raw

        try:
            loaded = json.loads(raw.strip())
        except Exception as exc:
            feedback = "JSON parser could not load the output: " + str(exc)
            continue
        if not isinstance(loaded, dict):
            feedback = "Output must be a JSON object at the root level."
            continue

        normalized = _normalize_reasoning_trace(
            loaded,
            candidates=candidates,
            candidate_tables=allowed_tables_clean,
            limit=limit,
            query=query,
        )

        violations = _validate_reasoning_trace(
            normalized,
            candidates=candidates,
            allowed_tables=allowed_tables_clean,
            limit=limit,
        )
        if not violations:
            return normalized, raw

        feedback = "Constraint corrections needed:\n" + "\n".join([f"- {v}" for v in violations])

    return None, last_raw

# ---------------------------------------
# Schema Linking & Execution Utilities
# (Schema Linking -> Value Retrieval/Answer)
# ---------------------------------------
def _build_selected_descriptions(columns: Sequence[str], include_desc: bool) -> str:
    if not include_desc or not columns:
        return "(tidak ada)"
    schema = _load_schema_description()
    lines = []
    for column in columns:
        if "." not in column:
            continue
        table, name = column.split(".", 1)
        meta = schema.get(table, {}).get("columns", {}).get(name, {})
        if meta:
            description = (meta.get("description") or "").strip().replace("\n", " ")
            if len(description) > 140:
                description = description[:137] + "..."
            lines.append(f"{column} | tipe={meta.get('type')} | {description}")
        else:
            lines.append(column)
    return "\n".join(lines) if lines else "(tidak ada)"


def _append_sql_to_latest_log(sql_text: str) -> None:
    # Logging disabled: keep as no-op to avoid writing artifacts to disk.
    return


def _tables_from_columns(columns: Sequence[str]) -> List[str]:
    seen = set()
    tables: List[str] = []
    for column in columns:
        if "." not in column:
            continue
        table = column.split(".", 1)[0]
        if table and table not in seen:
            tables.append(table)
            seen.add(table)
    return tables


def _all_schema_columns_for_table(table: str) -> List[str]:
    schema = _load_db_schema_from_db_sql()
    t = (table or "").strip().lower()
    if not t or t not in schema:
        return []
    cols = sorted(list(schema.get(t, set())))
    return [f"{t}.{c}" for c in cols]


def _rank_columns_for_no_join(query: str, table: str, columns: Sequence[str]) -> List[str]:
    """Rank single-table columns by how likely they answer the query.

    Uses table/column names plus English descriptions from schema JSON.
    This only applies to the NO-JOIN pipeline.
    """

    schema = _load_schema_description()
    t = (table or "").strip().lower()
    q = re.sub(r"[^a-z0-9_\s]", " ", (query or "").lower())
    q_tokens = [tok for tok in q.split() if tok]
    q_text = " ".join(q_tokens)

    def score_column(col: str) -> tuple[int, int, str]:
        cc = (col or "").strip().lower()
        if "." not in cc:
            return (0, 0, cc)
        table_name, column_name = cc.split(".", 1)
        if table_name != t:
            return (-999, 0, cc)

        meta = schema.get(table_name, {}).get("columns", {}).get(column_name, {}) if schema else {}
        desc = str(meta.get("description") or "").lower()
        table_desc = str(schema.get(table_name, {}).get("table_description") or "").lower() if schema else ""

        col_tokens = [tok for tok in re.split(r"[_\W]+", column_name) if tok]

        score = 0
        # Strong signal: exact column token overlap with query.
        for tok in col_tokens:
            if tok in q_tokens:
                score += 6
            elif tok in q_text:
                score += 3

        # Descriptions provide semantic hints for ambiguous columns.
        for tok in q_tokens:
            if tok in desc:
                score += 2
            if tok in table_desc:
                score += 1

        # Common query cues.
        if "id" in col_tokens and any(tok in q_tokens for tok in ["id", "employee", "applicant"]):
            score += 3
        if "name" in col_tokens and any(tok in q_tokens for tok in ["name", "first", "last"]):
            score += 3
        if "date" in column_name and any(tok in q_tokens for tok in ["date", "when", "time"]):
            score += 3
        if any(tok in q_tokens for tok in ["active", "status", "terminated", "termination"]) and "status" in column_name:
            score += 3

        # Aggregation signals - boost ID cols for COUNT queries (COUNT(emp_id), COUNT(id))
        _agg_q = any(tok in q_tokens for tok in ["many", "count", "total", "number", "how"])
        if _agg_q and (column_name.endswith("_id") or column_name == "id"):
            score += 5  # COUNT(emp_id) pattern
        if _agg_q and any(tok in q_tokens for tok in ["average", "avg", "mean", "sum"]):
            # Boost numeric-type columns for AVG/SUM
            col_type = str(meta.get("type") or "").lower()
            if any(t in col_type for t in ("int", "float", "decimal", "double", "numeric")):
                score += 4

        # GROUP BY signals - boost categorical columns (varchar/enum) for "per/by/each" queries
        _grp_q = any(tok in q_tokens for tok in ["per", "each", "group", "by", "unit", "division",
                                                   "department", "zone", "type", "level", "outcome"])
        if _grp_q:
            col_type = str(meta.get("type") or "").lower()
            if any(t in col_type for t in ("varchar", "char", "text", "enum")):
                score += 3

        # HAVING/threshold signals - boost aggregable numeric columns
        _having_q = any(tok in q_tokens for tok in ["more", "over", "exceed", "above", "less", "below",
                                                      "highest", "lowest", "top", "best", "worst"])
        if _having_q:
            col_type = str(meta.get("type") or "").lower()
            if any(t in col_type for t in ("int", "float", "decimal", "double")):
                score += 3
            if column_name.endswith("_id") or column_name == "id":
                score += 2  # COUNT(id) for HAVING COUNT(...) > N

        # Prefer primary identifiers and direct measures to appear early.
        if column_name == "emp_id" or column_name == "employee_id" or column_name.endswith("_id"):
            score += 2

        # Stable deterministic tiebreaker: shorter column names first.
        return (score, -len(column_name), cc)

    ranked = sorted(list(columns or []), key=score_column, reverse=True)
    # Remove duplicates while preserving order.
    seen: set[str] = set()
    out: List[str] = []
    for col in ranked:
        cc = (col or "").strip().lower()
        if cc and cc not in seen:
            out.append(cc)
            seen.add(cc)
    return out


# =========================================================================
# [THESIS CORE COMPONENT: Context Normalization]
# Memfilter jumlah kolom dan tabel secara heuristik setelah SPLADE
# agar beban konteks pada prompt (ukuran prompt) menjadi jauh lebih efisien.
# Termasuk fungsi _normalize_no_join_context dan _normalize_join_context.
# =========================================================================
def _normalize_no_join_context(
    *,
    query: str,
    selected_tables: Sequence[str],
    allowed_tables: Sequence[str],
    columns: Sequence[str],
    columns_for_sql: Sequence[str],
) -> tuple[List[str], List[str], List[str]]:
    """Force a single-table context for the NO-JOIN pipeline.

    Returns: (selected_tables_1, columns_1, columns_for_sql_1)
    """

    schema = _load_db_schema_from_db_sql()
    selected = [str(t).strip().lower() for t in (selected_tables or []) if str(t).strip()]
    allowed = [str(t).strip().lower() for t in (allowed_tables or []) if str(t).strip()]

    # Pick a primary table (prefer selected_tables, then allowed_tables, then any schema table).
    primary = ""
    for t in selected:
        if t in schema:
            primary = t
            break
    if not primary:
        for t in allowed:
            if t in schema:
                primary = t
                break
    if not primary and schema:
        primary = next(iter(schema.keys()))

    selected_1 = [primary] if primary else []

    def _keep_only_table(cols: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for c in cols or []:
            cc = (c or "").strip().lower()
            if not cc or "." not in cc:
                continue
            if primary and not cc.startswith(primary + "."):
                continue
            if cc not in seen:
                out.append(cc)
                seen.add(cc)
        return out

    # For NO-JOIN, rank all schema columns of primary table but cap to TOP_N.
    # Keeping only top-12 is sufficient and reduces LLM prompt size -> faster inference.
    _TOP_N_NO_JOIN = 12
    primary_schema_cols = _all_schema_columns_for_table(primary) if primary else []
    ranked_full = _rank_columns_for_no_join(
        query, primary, primary_schema_cols or _keep_only_table(columns)
    )
    columns_1 = ranked_full[:_TOP_N_NO_JOIN]
    columns_for_sql_1 = ranked_full[:_TOP_N_NO_JOIN]

    return selected_1, columns_1, columns_for_sql_1


def _normalize_join_context(
    *,
    selected_tables: Sequence[str],
    allowed_tables: Sequence[str],
    columns: Sequence[str],
    columns_for_sql: Sequence[str],
) -> tuple[List[str], List[str], List[str]]:
    """Restrict JOIN pipeline context to selected/allowed tables and schema-valid columns."""

    schema = _load_db_schema_from_db_sql()
    selected = [str(t).strip().lower() for t in (selected_tables or []) if str(t).strip()]
    allowed = [str(t).strip().lower() for t in (allowed_tables or []) if str(t).strip()]

    # Keep only schema-known tables.
    selected_keep = [t for t in selected if t in schema]
    if not selected_keep:
        selected_keep = [t for t in allowed if t in schema]

    selected_set = set(selected_keep)

    def _keep_only_selected_tables(cols: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for c in cols or []:
            cc = (c or "").strip().lower()
            if not cc or "." not in cc:
                continue
            t = cc.split(".", 1)[0]
            if selected_set and t not in selected_set:
                continue
            if cc not in seen:
                out.append(cc)
                seen.add(cc)
        return out

    columns_1 = _keep_only_selected_tables(columns)
    columns_for_sql_1 = _keep_only_selected_tables(columns_for_sql)

    # If allowed list got empty, fall back to schema cols for selected tables.
    if selected_keep and not columns_for_sql_1:
        for t in selected_keep:
            columns_for_sql_1.extend(_all_schema_columns_for_table(t))

    return selected_keep, columns_1, columns_for_sql_1


def _normalize_nested_context(
    *,
    query: str,
    selected_tables: Sequence[str],
    allowed_tables: Sequence[str],
    columns: Sequence[str],
    columns_for_sql: Sequence[str],
    nested_pattern: str = "none",
) -> tuple[List[str], List[str], List[str]]:
    """Context for queries that need subqueries (nested_needed=True, join_needed=False).

    Unlike _normalize_no_join_context (single table only), this function keeps columns
    from ALL relevant tables because subqueries may reference a second table
    (e.g., IN subquery: WHERE emp_id IN (SELECT employee_id FROM training_and_development ...)).
    """

    schema = _load_db_schema_from_db_sql()

    # Collect all candidate tables from selected + allowed, preserving order, filtering by schema.
    _seen_t: set[str] = set()
    all_candidate = []
    for _t in list(selected_tables) + list(allowed_tables):
        _tl = str(_t).strip().lower()
        if _tl and _tl in schema and _tl not in _seen_t:
            all_candidate.append(_tl)
            _seen_t.add(_tl)

    if not all_candidate:
        all_candidate = list(schema.keys())[:2]

    valid_set = set(all_candidate)

    def _keep_valid(cols: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for c in cols or []:
            cc = (c or "").strip().lower()
            if not cc or "." not in cc:
                continue
            t = cc.split(".", 1)[0]
            if t in valid_set and cc not in seen:
                out.append(cc)
                seen.add(cc)
        return out

    columns_1 = _keep_valid(columns)
    columns_for_sql_1 = _keep_valid(columns_for_sql)

    primary_table = all_candidate[0] if all_candidate else ""

    # For scalar_comparison / having_subquery: self-subquery on primary table.
    # Ensure all primary table columns are available (subquery AVG/MAX needs them).
    if nested_pattern in ("scalar_comparison", "having_subquery") and primary_table:
        _primary_cols = _all_schema_columns_for_table(primary_table)
        _seen_col = set(columns_for_sql_1)
        for _col in _primary_cols[:30]:
            if _col not in _seen_col:
                columns_for_sql_1.append(_col)
                _seen_col.add(_col)

    # For in_subquery / correlated_lookup: needs a second table in the subquery.
    elif nested_pattern in ("in_subquery", "correlated_lookup") and len(all_candidate) >= 2:
        _subquery_table = all_candidate[1]
        _sub_cols = _all_schema_columns_for_table(_subquery_table)
        _seen_col = set(columns_for_sql_1)
        for _col in _sub_cols[:20]:
            if _col not in _seen_col:
                columns_for_sql_1.append(_col)
                _seen_col.add(_col)
        # Also ensure primary table has all columns available
        if primary_table:
            _primary_cols = _all_schema_columns_for_table(primary_table)
            for _col in _primary_cols[:20]:
                if _col not in _seen_col:
                    columns_for_sql_1.append(_col)
                    _seen_col.add(_col)

    return all_candidate, columns_1, columns_for_sql_1


def _is_valid_sql_start(line: str) -> bool:
    """Return True if the line looks like a real SELECT clause, not prose."""
    stripped = line.strip()
    lowered = stripped.lower()
    if not lowered.startswith("select"):
        return False
    # After SELECT there must be at least a space/column, not pure prose markers
    after_select = stripped[6:].lstrip()
    if not after_select:
        return False  # bare "SELECT" with nothing after
    # Prose markers that indicate this is a comment/explanation, not SQL
    prose_starts = ("-", "#", "*", "Note", "note", "Step", "step",
                    "The", "the", "We", "we", "This", "this",
                    "To", "to", "In", "//", "/*")
    if after_select.startswith(prose_starts):
        return False
    return True


def _clean_sql(sql_text: str) -> str:
    sql_text = sql_text.strip().strip("`")
    lines = [line.strip() for line in sql_text.splitlines() if line.strip()]
    statement: List[str] = []
    in_statement = False
    for line in lines:
        lowered = line.lower()
        if not in_statement:
            if lowered.startswith("select") and _is_valid_sql_start(line):
                in_statement = True
            else:
                continue  # skip prose lines before SQL starts
        if in_statement:
            # Break if a SECOND top-level valid SELECT appears (not subquery)
            if lowered.startswith("select") and statement and _is_valid_sql_start(line):
                break
            if line.startswith("```"):
                break
            # Stop collecting if line looks like prose after SQL has started
            # but only if we already have some real SQL content
            if statement and line.startswith(("#", "Note:", "note:", "--", "/*", "Step", "step")):
                break
            statement.append(line)
            if line.endswith(";"):
                break
    cleaned = " ".join(statement).strip() or sql_text
    cleaned = cleaned.strip("`")
    if ";" in cleaned:
        # Take only the SQL part before the first semicolon, then re-append it.
        # Strip trailing prose/notes that the LLM sometimes adds after ';'.
        cleaned = cleaned.split(";", 1)[0].strip() + ";"
    # Further strip anything after ';' - e.g. "Note: ...", comments, explanation prose.
    _semi_idx = cleaned.find(";")
    if _semi_idx != -1:
        cleaned = cleaned[:_semi_idx + 1].strip()
    # Detect degenerate case: result is just "SELECT;" (no columns) -> fallback to full scan
    _bare_select = cleaned.lower().rstrip()
    if _bare_select in ("select;", "select") or (_bare_select.startswith("select") and len(_bare_select) < 10):
        # Try scanning again allowing any SELECT line regardless of prose check
        for line in lines:
            if line.lower().startswith("select") and not _is_valid_sql_start(line):
                continue  # still skip clear prose
            if line.lower().startswith("select") and _is_valid_sql_start(line):
                fallback = line
                if not fallback.endswith(";"):
                    fallback += ";"
                cleaned = fallback
                break
    lowered_all = cleaned.lower()
    first = lowered_all.find("select")
    if first != -1:
        # Find the SECOND SELECT that is at parenthesis depth 0 (not inside a subquery).
        # This prevents cutting subqueries like: WHERE id IN (SELECT ... FROM ...).
        _depth = 0
        _in_sq = False
        _in_dq = False
        _pos = first + 6
        _second_top = -1
        while _pos < len(cleaned):
            _ch = cleaned[_pos]
            if _ch == "'" and not _in_dq:
                _in_sq = not _in_sq
            elif _ch == '"' and not _in_sq:
                _in_dq = not _in_dq
            if not _in_sq and not _in_dq:
                if _ch == "(":
                    _depth += 1
                elif _ch == ")":
                    _depth = max(0, _depth - 1)
                elif _depth == 0 and lowered_all[_pos:_pos + 6] == "select":
                    _pre_ok = _pos == 0 or not (
                        lowered_all[_pos - 1].isalnum() or lowered_all[_pos - 1] == "_"
                    )
                    _post_ok = (_pos + 6 >= len(cleaned)) or not (
                        lowered_all[_pos + 6].isalnum() or lowered_all[_pos + 6] == "_"
                    )
                    if _pre_ok and _post_ok:
                        _second_top = _pos
                        break
            _pos += 1
        if _second_top != -1:
            cleaned = cleaned[:_second_top].rstrip()
            if not cleaned.endswith(";"):
                cleaned += ";"
    return cleaned



def _dedup_boolean_conditions(sql: str) -> str:
    try:
        lowered = sql.lower()
        where_idx = lowered.find(" where ")
        if where_idx == -1:
            return sql
        end_positions = [
            lowered.find(keyword, where_idx + 7)
            for keyword in [" group by ", " order by ", " limit ", ";"]
        ]
        end_positions = [pos for pos in end_positions if pos != -1]
        end_idx = min(end_positions) if end_positions else len(sql)

        head = sql[: where_idx + 7]
        where_body = sql[where_idx + 7 : end_idx]
        tail = sql[end_idx:]

        # Depth-aware split: only split AND/OR at parenthesis depth 0.
        # Prevents corruption of subqueries: WHERE a=(SELECT ... WHERE x AND y)
        cond_parts: List[str] = []
        conn_parts: List[str] = []
        _dep = 0
        _insq = False
        _indq = False
        _cur: List[str] = []
        _i = 0
        _wbl = where_body.lower()
        while _i < len(where_body):
            _c = where_body[_i]
            if _c == "'" and not _indq:
                _insq = not _insq
            elif _c == '"' and not _insq:
                _indq = not _indq
            if not _insq and not _indq:
                if _c == "(":
                    _dep += 1
                elif _c == ")":
                    _dep = max(0, _dep - 1)
                elif _dep == 0:
                    _m = None
                    for _kw in (" and ", " or "):
                        if _wbl[_i:_i + len(_kw)] == _kw:
                            _m = _kw.strip().upper()
                            break
                    if _m:
                        _piece = "".join(_cur).strip()
                        if _piece:
                            cond_parts.append(_piece)
                        conn_parts.append(_m)
                        _cur = []
                        _i += len(_m) + 2
                        continue
            _cur.append(_c)
            _i += 1
        _last = "".join(_cur).strip()
        if _last:
            cond_parts.append(_last)

        if not cond_parts:
            return sql

        def normalize(condition: str) -> str:
            return re.sub(r"\s+", " ", condition.strip()).lower()

        seen: set[str] = set()
        conditions: List[str] = []
        connectors: List[str] = []
        for _j, _piece in enumerate(cond_parts):
            _n = normalize(_piece)
            if _n not in seen:
                seen.add(_n)
                conditions.append(_piece)
                if _j > 0 and (_j - 1) < len(conn_parts):
                    connectors.append(conn_parts[_j - 1])

        if not conditions:
            return sql

        rebuilt = conditions[0]
        for idx, condition in enumerate(conditions[1:]):
            conn = connectors[idx] if idx < len(connectors) else "AND"
            rebuilt += f" {conn} {condition}"
        return head + rebuilt + tail
    except Exception:
        return sql


def _sql_contains_join(sql: str) -> bool:
    expression, _ = _parse_sql_ast(sql)
    if expression is None:
        return False
    exp_mod = _get_sqlglot()["exp"]
    return any(True for _ in expression.find_all(exp_mod.Join))


def _extract_table_tokens_from_sql(sql: str) -> List[str]:
    """Extract table names used in SQL via sqlglot AST."""

    expression, _ = _parse_sql_ast(sql)
    if expression is None:
        return []

    exp_mod = _get_sqlglot()["exp"]
    tokens: List[str] = []
    for table_expr in expression.find_all(exp_mod.Table):
        table_name = (table_expr.name or "").strip()
        if table_name:
            tokens.append(table_name)
    return tokens


def _select_sql_fewshot_block(
    join_needed: bool,
    nested_needed: bool,
    nested_pattern: str = "none",
    adv_agg: bool = False,
    inject_all: bool = False,
) -> str:
    """Return curated few-shot examples sesuai query type.

    [OPT] Memilih ~8-12 dari 24 examples untuk mengurangi panjang prompt
    SQL (prefill token) hingga ~50% dibanding mengirim semua examples.
    """
    # Catalog: (kategori, label, query_example, sql_example)
    _ex = [
        # ── EASY ─────────────────────────────────────────────────────────────
        # (semua pertanyaan berikut TIDAK ada di ground truth 001-060)
        ("base", "Easy - SELECT WHERE department",
         "List the first name and email of employees in department 'Production'.",
         "SELECT ed.first_name, ed.ad_email FROM employee_data AS ed WHERE ed.department_type = 'Production';"),
        ("no_join", "Easy - DISTINCT column",
         "List all unique termination types from employee data.",
         "SELECT DISTINCT ed.termination_type FROM employee_data AS ed;"),
        ("no_join", "Easy - DISTINCT ORDER BY LIMIT different table",
         "Show the 5 most recent training dates in descending order.",
         "SELECT DISTINCT td.training_date FROM training_and_development AS td ORDER BY td.training_date DESC LIMIT 5;"),
        ("no_join", "Easy - ORDER BY LIMIT single table cost",
         "List the top 5 applicants with the highest desired salary.",
         "SELECT rd.applicant_id, rd.desired_salary FROM recruitment_data AS rd ORDER BY rd.desired_salary DESC LIMIT 5;"),
        # ── MEDIUM ───────────────────────────────────────────────────────────
        ("base", "Medium - COUNT single table applicants",
         "How many applicants are in the recruitment data?",
         "SELECT COUNT(rd.applicant_id) FROM recruitment_data AS rd;"),
        ("no_join", "Medium - COUNT WHERE satisfaction",
         "How many engagement surveys have a satisfaction score of 5?",
         "SELECT COUNT(ee.id) FROM employee_engagement AS ee WHERE ee.satisfaction_score = 5;"),
        ("no_join", "Medium - AVG GROUP BY program",
         "What is the average training duration for each training program?",
         "SELECT td.training_program_name, AVG(td.training_duration_days) FROM training_and_development AS td GROUP BY td.training_program_name;"),
        ("base", "Medium - COUNT GROUP BY survey date",
         "How many engagement surveys were recorded on each survey date?",
         "SELECT ee.survey_date, COUNT(ee.id) FROM employee_engagement AS ee GROUP BY ee.survey_date;"),
        ("no_join", "Medium - COUNT GROUP BY marital status",
         "How many employees have each marital status?",
         "SELECT ed.marital_desc, COUNT(ed.emp_id) FROM employee_data AS ed GROUP BY ed.marital_desc;"),
        ("join", "Medium - JOIN COUNT GROUP BY division",
         "How many training sessions were attended by employees in each division?",
         "SELECT ed.division, COUNT(td.id) FROM employee_data AS ed JOIN training_and_development AS td ON td.employee_id = ed.emp_id GROUP BY ed.division;"),
        # ── HARD ─────────────────────────────────────────────────────────────
        ("adv_agg", "Hard - HAVING COUNT > literal location",
         "Which training locations hosted more than 3 sessions? Show location and session count.",
         "SELECT td.location, COUNT(td.id) FROM training_and_development AS td GROUP BY td.location HAVING COUNT(td.id) > 3;"),
        ("adv_agg", "Hard - HAVING COUNT supervisors top N",
         "Show the top 5 supervisors with the most employees, including supervisor name and count.",
         "SELECT ed.supervisor, COUNT(ed.emp_id) FROM employee_data AS ed GROUP BY ed.supervisor ORDER BY COUNT(ed.emp_id) DESC LIMIT 5;"),
        ("adv_agg", "Hard - HAVING COUNT+AVG employee rating",
         "Find pay zones that have more than 10 employees and their average current rating.",
         "SELECT ed.pay_zone, AVG(ed.current_employee_rating) FROM employee_data AS ed GROUP BY ed.pay_zone HAVING COUNT(ed.emp_id) > 10;"),
        ("join_adv", "Hard - JOIN HAVING AVG satisfaction",
         "Show states where the average satisfaction score is above 3.5.",
         "SELECT ed.state, AVG(ee.satisfaction_score) FROM employee_data AS ed JOIN employee_engagement AS ee ON ee.employee_id = ed.emp_id GROUP BY ed.state HAVING AVG(ee.satisfaction_score) > 3.5;"),
        ("join", "Hard - JOIN GROUP BY top N training cost",
         "Show the top 10 employees with the highest total training cost. Include first name and total cost.",
         "SELECT ed.first_name, SUM(td.training_cost) FROM employee_data AS ed JOIN training_and_development AS td ON td.employee_id = ed.emp_id GROUP BY ed.first_name ORDER BY SUM(td.training_cost) DESC LIMIT 10;"),
        ("adv_agg", "Hard - GROUP BY job function AVG rating",
         "Which 3 job functions have the highest average current employee rating?",
         "SELECT ed.job_function_description, AVG(ed.current_employee_rating) FROM employee_data AS ed GROUP BY ed.job_function_description ORDER BY AVG(ed.current_employee_rating) DESC LIMIT 3;"),
        # ── EXTRA (NESTED) ────────────────────────────────────────────────────
        ("nested", "Extra - IN subquery by trainer name",
         "Show the first names of employees who were trained in the location 'Chicago'.",
         "SELECT ed.first_name FROM employee_data AS ed WHERE ed.emp_id IN (SELECT td.employee_id FROM training_and_development AS td WHERE td.location = 'Chicago');"),
        ("nested", "Extra - IN subquery by program type",
         "Show the employee IDs of employees who completed a 'Compliance Training' program.",
         "SELECT DISTINCT ed.emp_id FROM employee_data AS ed WHERE ed.emp_id IN (SELECT td.employee_id FROM training_and_development AS td WHERE td.training_program_name = 'Compliance Training');"),
        ("nested", "Extra - correlated lookup same division",
         "Show the first names of employees who work in the same division as employee with emp_id 1010.",
         "SELECT ed.first_name FROM employee_data AS ed WHERE ed.division = (SELECT ed2.division FROM employee_data AS ed2 WHERE ed2.emp_id = 1010);"),
        ("nested", "Extra - scalar_comparison applicant experience",
         "List the emails of applicants who have more years of experience than applicant 1005.",
         "SELECT rd.email FROM recruitment_data AS rd WHERE rd.years_of_experience > (SELECT rd2.years_of_experience FROM recruitment_data AS rd2 WHERE rd2.applicant_id = 1005);"),
        ("nested", "Extra - scalar_comparison JOIN satisfaction active",
         "Show the first names of employees with a satisfaction score lower than the average of all Contract employees.",
         "SELECT ed.first_name FROM employee_data AS ed JOIN employee_engagement AS ee ON ee.employee_id = ed.emp_id WHERE ee.satisfaction_score < (SELECT AVG(ee2.satisfaction_score) FROM employee_engagement AS ee2 JOIN employee_data AS ed2 ON ee2.employee_id = ed2.emp_id WHERE ed2.employee_type = 'Contract');"),
        ("nested", "Extra - HAVING avg subquery by department",
         "Which business units have an average satisfaction score below 3? Show unit and average score.",
         "SELECT ed.business_unit, AVG(ee.satisfaction_score) FROM employee_data AS ed JOIN employee_engagement AS ee ON ee.employee_id = ed.emp_id GROUP BY ed.business_unit HAVING AVG(ee.satisfaction_score) < 3;"),
        ("nested", "Extra - JOIN WHERE col = MIN subquery engagement",
         "Show the first name of the employee with the lowest work life balance score.",
         "SELECT ed.first_name FROM employee_data AS ed JOIN employee_engagement AS ee ON ee.employee_id = ed.emp_id WHERE ee.work_life_balance_score = (SELECT MIN(ee2.work_life_balance_score) FROM employee_engagement AS ee2);"),
        ("nested", "Extra - scalar_comparison same title",
         "Show the first and last names of employees with the same title as the employee with emp_id 1001.",
         "SELECT ed.first_name, ed.last_name FROM employee_data AS ed WHERE ed.title = (SELECT ed2.title FROM employee_data AS ed2 WHERE ed2.emp_id = 1001);"),
    ]

    # Pilih kategori berdasarkan query type
    if inject_all:
        cats = {"base", "no_join", "join", "adv_agg", "join_adv", "nested"}
    elif nested_needed:
        cats = {"base", "nested"}
        if join_needed:
            cats.add("join")
        if adv_agg:
            cats.add("adv_agg")
    elif join_needed:
        cats = {"base", "join"}
        if adv_agg:
            cats.add("adv_agg")
            cats.add("join_adv")
        else:
            cats.add("no_join")
    else:
        cats = {"base", "no_join"}
        if adv_agg:
            cats.add("adv_agg")

    selected = [(lbl, q, s) for cat, lbl, q, s in _ex if cat in cats]
    lines: List[str] = []
    for i, (lbl, q_ex, sql_ex) in enumerate(selected, 1):
        lines.append(f"\nFew-shot example {i} ({lbl}):")
        lines.append(f"Query: {q_ex}")
        lines.append(f"SQL: {sql_ex}")
    return "\n".join(lines)


def _build_sql_prompt(
    *,
    query: str,
    selected_tables: Sequence[str],
    allowed_columns: Sequence[str],
    reasoning_trace_json: str,
    selected_desc_block: str,
    join_needed: bool,
    violation_hint: str = "",
    join_relations_block: str = "",
    require_join: bool = False,
    nested_needed: bool = False,
    nested_pattern: str = "none",
    adv_agg_needed: bool = False,
    inject_all_fewshots: bool = False,
) -> str:
    """Create the SQL prompt with stricter join constraints.

    If join_needed is False, we explicitly forbid JOIN and multi-table FROM.
    """

    selected_tables_list = list(selected_tables)
    tables_str = ", ".join(selected_tables_list) if selected_tables_list else "(none)"
    cols_str = ", ".join(list(allowed_columns)) if allowed_columns else "(none)"

    cols_by_table = _allowed_columns_by_table_block(allowed_columns, selected_tables_list)
    canonical_alias_lines = []
    for t in selected_tables_list:
        tt = str(t).strip().lower()
        if not tt:
            continue
        canonical_alias_lines.append(f"- {tt} AS {_canonical_alias_for_table(tt)}")
    canonical_alias_block = "\n".join(canonical_alias_lines).strip() if canonical_alias_lines else "(none)"

    join_policy = (
        "JOIN_POLICY: Use JOIN when join_needed=true and keep joins aligned with the listed foreign keys."
        if join_needed
        else "JOIN_POLICY: Use one-table SQL when join_needed=false."
    )
    if inject_all_fewshots:
        join_policy = ""

    join_required_block = ""
    if require_join:
        join_required_block = "\nJOIN_REQUIRED: The SQL MUST use JOIN (not a single-table query).\n"

    extra_hard = ""
    if not join_needed:
        only_table = selected_tables_list[0] if selected_tables_list else ""
        extra_hard = f"""
    SINGLE-TABLE TARGET:
    - Use exactly one FROM table.
    - Keep FROM on this table: {only_table or '(unspecified)'}
    - Keep all selected columns from that table.
    """
    if inject_all_fewshots:
        extra_hard = ""

    violation_block = ""
    if violation_hint.strip():
        violation_block = f"""
    IMPORTANT: Your previous output violated constraints:
    {violation_hint.strip()}
    Fix it now.
    """

    # [OPT] Pilih few-shot examples secara dinamis sesuai query type
    fewshot_block = _select_sql_fewshot_block(join_needed, nested_needed, nested_pattern, adv_agg_needed, inject_all=inject_all_fewshots)

    return f"""
You are a Text-to-SQL generator for an HR database with tables:
employee_data (alias: ed), employee_engagement (alias: ee), training_and_development (alias: td), recruitment_data (alias: rd).

Produce one SQL statement that answers the user query.

Generation rules:
1. Return only SQL text - no explanations, no markdown. NEVER add notes, comments, or prose.
2. Use tables from this list: {tables_str}.
3. Use columns from this list: {cols_str}.
4. Keep every column fully qualified with table name or canonical alias.
5. Use canonical aliases exactly as listed:
{canonical_alias_block}
6. Keep SQL structure aligned with query intent.
7. Add WHERE, GROUP BY, ORDER BY, LIMIT when requested by intent.
8. Keep JOIN conditions aligned with the provided foreign keys.
9. SUBQUERY RULES (CRITICAL):
   - If reasoning trace has nested_needed=true, you MUST include a subquery.
   - nested_pattern="scalar_comparison": Use WHERE col OP (SELECT AGG(col) FROM tbl2 AS alias2).
   - nested_pattern="in_subquery": Use WHERE col IN (SELECT col FROM tbl2 WHERE ...). NEVER convert to a JOIN.
   - nested_pattern="correlated_lookup": Use WHERE col = (SELECT col FROM tbl WHERE name='X').
   - nested_pattern="having_subquery": Use GROUP BY ... HAVING AGG(col) OP (SELECT AGG(col) FROM ...).
   - NEVER leave a subquery open: every '(' MUST have a matching ')'.
10. AGGREGATION RULES (CRITICAL):
    - "how many" / "count" / "total number" -> COUNT(primary_id_col). Use the ID col of the main table: COUNT(ed.emp_id), COUNT(ee.id), COUNT(td.id), COUNT(rd.applicant_id). NEVER COUNT(*) or COUNT(the_grouped_column).
    - "how many X resulted in each Y" -> SELECT Y_col, COUNT(id_col) FROM tbl GROUP BY Y_col. COUNT the ID column, NOT the Y column.
    - "average" / "avg" -> AVG(col) directly. NEVER ORDER BY LIMIT 1.
    - "total" / "sum" -> SUM(col).
    - "highest" / "maximum" of a SINGLE column -> MAX(col). NOT ORDER BY DESC LIMIT 1.
    - "lowest" / "minimum" of a SINGLE column -> MIN(col). NOT ORDER BY ASC LIMIT 1.
    - "for each" / "per" / "by X" / "in each" / "each X" -> MUST use GROUP BY. The grouped column MUST also appear in SELECT.
    - HAVING is required when filtering ON aggregated results (e.g., "more than X", "over Y", "exceed Z", "less than Z").
    - Single-table aggregation does NOT need a JOIN.
11. GROUP BY SELECT RULE (CRITICAL):
    - When using GROUP BY, ALL column(s) in GROUP BY MUST ALSO appear in the SELECT list.
    - WRONG: SELECT COUNT(td.id) FROM training_and_development AS td GROUP BY td.trainer
    - CORRECT: SELECT td.trainer, COUNT(td.id) FROM training_and_development AS td GROUP BY td.trainer
    - WRONG: SELECT COUNT(rd.education_level) FROM recruitment_data AS rd GROUP BY rd.education_level
    - CORRECT: SELECT rd.education_level, COUNT(rd.applicant_id) FROM recruitment_data AS rd GROUP BY rd.education_level
12. DISTINCT RULES:
    - "unique" / "distinct" / "different" / "all unique" -> SELECT DISTINCT col FROM tbl. NEVER use GROUP BY as a substitute for DISTINCT.
    - WRONG: SELECT rd.state FROM recruitment_data AS rd GROUP BY rd.state
    - CORRECT: SELECT DISTINCT rd.state FROM recruitment_data AS rd
13. IN-SUBQUERY RULE (CRITICAL):
    - "employees who attended X" / "employees trained by Z" / "employees who are in Y" -> WHERE ed.emp_id IN (SELECT td.employee_id FROM training_and_development AS td WHERE ...).
    - DO NOT convert IN-subquery to a JOIN.
14. NUMERIC LITERAL RULE (CRITICAL):
    - When query specifies a numeric threshold directly ("over 10 days", "more than 3", "above 70000"), use the literal number in HAVING/WHERE.
    - DO NOT replace numeric literal with a subquery unless query explicitly says "above the average" or "higher than the company average".
15. JOIN ECONOMY RULE (CRITICAL):
    - If ALL required columns exist in a SINGLE table, do NOT add a JOIN to another table.
    - Single-table queries: trainer sessions, training outcomes, salary stats, supervisor counts, division counts.
    - Only JOIN when the query REQUIRES columns from MULTIPLE tables simultaneously.
16. SELECT ONLY WHAT IS ASKED:
    - SELECT only the columns explicitly requested in the query.
    - WRONG: SELECT ed.first_name, ed.last_name FROM training_and_development ... (when query only asks for training_duration_days)
    - CORRECT: SELECT td.training_duration_days FROM training_and_development AS td ...
17. If advanced_aggregation_needed=true, use HAVING clause.
18. Output SQL as one complete statement on a single line ending with semicolon. STOP after the semicolon.

{join_policy}
{join_required_block}
{extra_hard}
{violation_block}

{fewshot_block}

ALLOWED JOIN RELATIONSHIPS:
{join_relations_block or '(none)'}

ALLOWED COLUMNS BY TABLE:
{cols_by_table or '(none)'}

REASONING TRACE (JSON):
{reasoning_trace_json}

COLUMN INFORMATION:
{selected_desc_block}

CRITICAL INSTRUCTIONS - AVOID FATAL ERRORS:
1. STRICT SCHEMA ENFORCEMENT: NEVER invent column names. Use ONLY columns from ALLOWED COLUMNS BY TABLE.
2. NO STATUS HALLUCINATION: NEVER invent columns like 'active', 'is_active'. Use 'employee_status' or 'exit_date'.
3. DO NOT copy columns from few-shot examples. Use schema context only.
4. NEVER guess join keys. Use exact ON clauses from ALLOWED JOIN RELATIONSHIPS.
5. If reasoning trace has nested_needed=true, always include (SELECT ...) subquery. NEVER substitute with ORDER BY LIMIT.
6. ALWAYS close every open parenthesis: if you write '(' you must write ')'.
7. GENDER: use 'gender_code' column with values 'Female' or 'Male' (NOT 'race_desc', NOT 'gender').
8. TERMINATION MAPPING: "resigned" -> termination_type = 'Resignation' | "involuntary" -> termination_type = 'Involuntary' | "Unk" -> termination_type = 'Unk'. NEVER use employee_status for termination type queries.
9. HIRE DATE: "hired after / hired before / start date" -> use start_date column, NOT exit_date or created_at.
10. OLDEST/YOUNGEST by birth -> ORDER BY dob ASC/DESC. Simple ORDER BY, not subquery.
11. GROUP BY MUST SELECT: Every column in GROUP BY MUST appear in SELECT. COUNT the id column, NOT the grouped column.
12. DISTINCT != GROUP BY: Use SELECT DISTINCT for uniqueness. Do NOT use GROUP BY as DISTINCT substitute.
13. NO TRAILING TEXT: Output ONLY the SQL statement ending with ';'. Do NOT add any text after ';'.
14. COLUMN-TABLE MAPPING:
    - current_employee_rating -> employee_data only (NOT employee_engagement)
    - work_life_balance_score, engagement_score, satisfaction_score -> employee_engagement only
    - training_duration_days, trainer, training_cost, training_outcome -> training_and_development only
    - supervisor -> employee_data only
    - department_type -> employee_data (NOT 'department')
    - emp_id -> employee_data PK | employee_id -> FK in other tables
15. SINGLE-TABLE ECONOMY: No JOIN if all needed cols are in one table.
16. IN-SUBQUERY: nested_pattern="in_subquery" -> WHERE col IN (SELECT ...) never JOIN.
17. EXACT EDUCATION MATCH: education_level = 'Master' NOT LIKE '%Master%' (unless fuzzy matching requested).

USER QUERY:
{query}

Return one complete SQL statement ending with ';'. Output NOTHING after the semicolon.
"""


def _generate_sql_with_retry(
    *,
    query: str,
    selected_tables: Sequence[str],
    allowed_columns: Sequence[str],
    reasoning_trace: Optional[Dict[str, Any]],
    reasoning_trace_json: str,
    selected_desc_block: str,
    sql_max_tokens: int,
    join_needed: bool = False,
    all_allowed_tables: Sequence[str] = (),
    max_attempts: int = 3,
    inject_all_fewshots: bool = False,
) -> str:
    """Generate SQL and retry if it violates critical join/table constraints."""

    allowed_table_set = {t.strip().lower() for t in selected_tables if str(t).strip()}
    # nested_needed_flag computed once (reused in both subquery check and table validator)
    nested_needed_flag = bool(
        reasoning_trace.get("nested_needed") if isinstance(reasoning_trace, dict) else False
    )
    # When nested_needed=True, subqueries may reference additional tables.
    # Expand the effective table set to include all pre-approved tables from SPLADE retrieval.
    if nested_needed_flag and all_allowed_tables:
        effective_table_set = allowed_table_set | {
            str(t).strip().lower() for t in all_allowed_tables if str(t).strip()
        }
    else:
        effective_table_set = allowed_table_set

    violations: List[str] = []
    last_raw = ""

    join_relations_block = _join_relations_block(selected_tables)
    require_join = join_needed and len({t for t in selected_tables if str(t).strip()}) > 1
    if inject_all_fewshots:
        require_join = False
    # [OPT] Cache nested context dari reasoning_trace sekali sebelum loop retry
    _rt_nested_pattern = str(
        reasoning_trace.get("nested_pattern") if isinstance(reasoning_trace, dict) else "none"
    ) or "none"
    _rt_adv_agg = bool(
        reasoning_trace.get("advanced_aggregation_needed") if isinstance(reasoning_trace, dict) else False
    )

    def _paren_balance_ok(sql: str) -> bool:
        balance = 0
        in_single = False
        in_double = False
        for ch in sql:
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            if in_single or in_double:
                continue
            if ch == "(":
                balance += 1
            elif ch == ")":
                balance -= 1
                if balance < 0:
                    return False
        return balance == 0

    def _unknown_qualified_columns(sql: str, allowed_cols: Sequence[str]) -> List[str]:
        """Return table-qualified column refs not present in allowed_cols."""

        expression, _ = _parse_sql_ast(sql)
        if expression is None:
            return []

        exp_mod = _get_sqlglot()["exp"]
        allowed = set([str(c).strip().lower() for c in allowed_cols if str(c).strip()])
        referenced_tables, alias_map = _extract_tables_and_aliases_ast(expression)
        used: List[str] = []

        for col_expr in expression.find_all(exp_mod.Column):
            col_name = (col_expr.name or "").strip().lower()
            if not col_name or col_name == "*":
                continue

            qualifier = (col_expr.table or "").strip().lower()
            if qualifier:
                table_name = alias_map.get(qualifier, qualifier)
                used.append(f"{table_name}.{col_name}")
            elif len(referenced_tables) == 1:
                only_table = next(iter(referenced_tables))
                used.append(f"{only_table}.{col_name}")

        seen = set()
        unknown: List[str] = []
        for item in used:
            if item in seen:
                continue
            seen.add(item)
            if item not in allowed:
                unknown.append(item)
        return unknown

    def _looks_dangling_in(sql: str) -> bool:
        s = re.sub(r"\s+", " ", sql.strip()).lower()
        return " in (" in s and not s.rstrip().endswith(");")

    def _is_sql_truncated(sql: str) -> bool:
        """Detect SQL that is truncated mid-subquery, e.g. ends with 'IN (' or '= ('."""
        s = re.sub(r"\s+", " ", (sql or "").strip()).lower().rstrip(";")
        # Ends with open subquery marker
        truncated_patterns = [
            r"in\s*\($",             # ends with IN (
            r"=\s*\($",             # ends with = (
            r"<\s*\($",             # ends with < (
            r">\s*\($",             # ends with > (
            r"\(\s*select\s*$",     # ends with (SELECT
            r"select\s+[\w.]+\s+from\s*$",  # truncated SELECT col FROM
        ]
        for pat in truncated_patterns:
            if re.search(pat, s):
                return True
        return False

    def _sql_has_subquery(sql: str) -> bool:
        """Check if SQL contains a subquery (SELECT inside parentheses)."""
        s = (sql or "").lower()
        return bool(re.search(r"\(\s*select\b", s))

    for attempt in range(1, max(1, max_attempts) + 1):
        violation_hint = "" if attempt == 1 else "\n".join(violations[-5:])
        prompt = _build_sql_prompt(
            query=query,
            selected_tables=selected_tables,
            allowed_columns=allowed_columns,
            reasoning_trace_json=reasoning_trace_json,
            selected_desc_block=selected_desc_block,
            join_needed=join_needed,
            violation_hint=violation_hint,
            join_relations_block=join_relations_block,
            require_join=require_join,
            nested_needed=nested_needed_flag,
            nested_pattern=_rt_nested_pattern,
            adv_agg_needed=_rt_adv_agg,
            inject_all_fewshots=inject_all_fewshots,
        )

        last_raw = _stream_llm_text(
            prompt,
            max_tokens=sql_max_tokens,
            repeat_penalty=1.1,
            interrupt_message="\n[Interrupted] Memotong generasi LLM untuk SQL.",
        )
        sql_final = _dedup_boolean_conditions(_clean_sql(last_raw))

        attempt_violations: List[str] = []
        if _is_sql_truncated(sql_final):
            attempt_violations.append(
                "SQL is truncated mid-subquery (ends with open parenthesis). Complete the subquery properly."
            )
        elif not _paren_balance_ok(sql_final):
            attempt_violations.append("Unbalanced parentheses detected.")
        if _looks_dangling_in(sql_final):
            attempt_violations.append("Dangling IN (...) clause detected.")

        _sql_has_join = _sql_contains_join(sql_final)
        if not join_needed and _sql_has_join and not inject_all_fewshots:
            attempt_violations.append("Found JOIN but join_needed=false.")

        if require_join and not _sql_has_join:
            attempt_violations.append("Missing JOIN but multiple tables are required.")

        if nested_needed_flag and not _sql_has_subquery(sql_final):
            nested_pat = str(
                reasoning_trace.get("nested_pattern") if isinstance(reasoning_trace, dict) else "none"
            )
            attempt_violations.append(
                f"nested_needed=true but SQL has no subquery (nested_pattern={nested_pat}). "
                "You MUST include (SELECT ...) in the WHERE, HAVING, or FROM clause."
            )

        unknown_cols = _unknown_qualified_columns(sql_final, allowed_columns)
        if unknown_cols:
            attempt_violations.append(
                "Referenced columns not in allowed list: " + ", ".join(unknown_cols[:12])
            )

        referenced_tables = _extract_table_tokens_from_sql(sql_final)
        if referenced_tables and effective_table_set:
            bad_tables = [t for t in referenced_tables if t not in effective_table_set]
            if bad_tables:
                attempt_violations.append(
                    "Referenced tables not in allowed list: " + ", ".join(sorted(set(bad_tables)))
                )

        # If join_needed=false AND nested_needed=false, enforce single-table constraint.
        # When nested=true, subqueries are allowed to reference additional tables.
        if not join_needed and not nested_needed_flag and referenced_tables and not inject_all_fewshots:
            distinct = []
            seen = set()
            for t in referenced_tables:
                if t not in seen:
                    distinct.append(t)
                    seen.add(t)
            if len(distinct) > 1:
                attempt_violations.append(
                    "Multiple tables detected but join_needed=false: " + ", ".join(distinct)
                )

        if not attempt_violations:
            return sql_final

        violations.extend([f"Attempt {attempt}: {v}" for v in attempt_violations])

    # If all attempts fail, return the best-effort cleaned SQL.
    return _dedup_boolean_conditions(_clean_sql(last_raw))


# =========================
# 11. Core ask() pipeline
# =========================
def ask(
    query: str,
    top_k: int = 10,
    limit: int = 5,
    max_tokens: int = 128,
    reasoning_max_tokens: int = 512,   # [OPT] 512 sudah cukup untuk format S1-S5 CoT
    sql_max_tokens: int = 512,          # [OPT] SQL HR database valid jarang melebihi 200 token
    include_desc: bool = True,
    use_static_rules: bool = False,
    top_k_tables: int = 5,
    restrict_to_top_tables: bool = False,
    splade_use_desc: bool = True,
    splade_include_table_desc_in_col: bool = True,
    use_vector_store: bool = True,
    disable_splade: bool = False,
    disable_decomp: bool = False,
    *,
    step_printer: Optional[Callable[[str], None]] = None,
    emit_step_trace: bool = True,
):
    def _emit(message: str) -> None:
        if step_printer is not None:
            step_printer(message)

    llm_job_counter = 0

    def _emit_llm_job(title: str) -> int:
        """Emit a numbered LLM job header and return the job number."""

        nonlocal llm_job_counter
        llm_job_counter += 1
        _emit("")
        _emit(f"[LLM Job {llm_job_counter}] {title}")
        return llm_job_counter

    def _emit_pipeline_step(message: str) -> None:
        _emit(message)

    if use_static_rules:
        _emit("[Info] use_static_rules/--static-rules is deprecated and ignored (rule-based disabled).")
    use_static_rules = False

    if emit_step_trace:
        _emit("[Pipeline] Schema retrieval")
        _emit_pipeline_step("[Step R1] Load schema docs + vector store assets")
        _emit_pipeline_step(
            f"[Step R2] Retrieve top-{top_k} candidate columns (vector_store={use_vector_store})"
        )

    if disable_splade:
        if emit_step_trace:
            _emit_pipeline_step("[Step R2] Bypass SPLADE, loading full schema manually")
        full_schema = _load_db_schema_from_db_sql()
        candidates_raw = []
        for tbl, cols in full_schema.items():
            for col in cols:
                candidates_raw.append(f"{tbl}.{col}")
    else:
        candidates_raw = get_splade_candidates(
            query,
            top_k=top_k,
            top_k_tables=top_k_tables,
            restrict_to_top_tables=restrict_to_top_tables,
            splade_use_desc=splade_use_desc,
            splade_include_table_desc_in_col=splade_include_table_desc_in_col,
            llm_table_preselect=False,
            use_vector_store=use_vector_store,
        )
    # Tidak lagi menggunakan rule-based prioritization; murni dari SPLADE/vector store.
    # Simpan kandidat mentah (sebelum augmentasi key columns) untuk keperluan breakdown/debug.
    splade_candidates_raw = list(candidates_raw)
    candidates = candidates_raw

    if emit_step_trace:
        preview_n = 8
        preview = ", ".join(candidates[:preview_n])
        suffix = " ..." if len(candidates) > preview_n else ""
        _emit(f"[Result] Candidate columns preview: {preview}{suffix}")

    # First-pass table shortlist from retrieval.
    candidate_tables = _collect_candidate_tables(candidates)

    # Prefer retrieval-based top tables (from vector store) when available.
    allowed_tables = list(_last_preselected_tables or [])
    if allowed_tables:
        allowed_tables = [t for t in allowed_tables if t in set(candidate_tables)]
    if not allowed_tables:
        allowed_tables = _rank_tables_by_candidate_frequency(candidates, top_k_tables)
    # Ensure allowed tables are a subset of candidate tables.
    if allowed_tables:
        allowed_tables = [t for t in allowed_tables if t in set(candidate_tables)]
    if not allowed_tables:
        allowed_tables = candidate_tables

    # Ensure join keys/PK columns are available during reasoning (selected_columns must be candidates).
    candidates = _augment_candidates_with_key_columns(candidates, allowed_tables=allowed_tables)

    metadata = build_column_metadata(candidates) if include_desc else []

    desc_block = _format_column_descriptions(metadata, include_desc)
    candidates_str = "\n".join(candidates)
    candidate_tables = _collect_candidate_tables(candidates)

    candidate_tables_str = "\n".join(candidate_tables) if candidate_tables else "(none)"
    table_desc_block = _tables_block_from_description_for_tables(allowed_tables) if allowed_tables else "(tidak ada)"
    mapping_block = _format_mapping_block(use_static_rules)

    _log_prompt_context(
        {
            "query": query,
            "top_k": top_k,
            "limit": limit,
            "include_desc": include_desc,
            "use_static_rules": use_static_rules,
            "top_k_tables": top_k_tables,
            "restrict_to_top_tables": restrict_to_top_tables,
            "splade_use_desc": splade_use_desc,
            "splade_include_table_desc_in_col": splade_include_table_desc_in_col,
            "candidate_tables": candidate_tables,
            "mapping_block": mapping_block,
            "llm_preselected_tables": _last_preselected_tables,
            "candidate_tables_str": candidate_tables_str,
            "candidates_str": candidates_str,
            "desc_block": desc_block,
            "candidates": candidates,
        }
    )

    if disable_decomp:
        if emit_step_trace:
            _emit_llm_job("Bypass Reasoning Trace (CoT Disabled - Inject All Few-shots)")
        reasoning_trace = None
        reasoning_trace_raw = ""
        output_text = ""
        columns = list(candidates)
        selected_tables = list(candidate_tables)
        columns_for_sql = list(candidates)
        join_needed = len(set(candidate_tables)) > 1
        nested_needed = False
        nested_pattern_val = "none"
        adv_agg_flag = False
    else:
        if emit_step_trace:
            _emit_llm_job("Reasoning trace JSON (tables + columns planning)")
            _emit("[Thinking...] Generating reasoning trace JSON...")
            if allowed_tables:
                _emit(f"[Context] Allowed tables for reasoning: {', '.join(allowed_tables)}")

        reasoning_trace, reasoning_trace_raw = _build_reasoning_trace(
            query,
            candidates=candidates,
            desc_block=desc_block,
            table_desc_block=table_desc_block,
            allowed_tables=allowed_tables,
            limit=limit,
            max_tokens=max(256, reasoning_max_tokens),
        )

        output_text = reasoning_trace_raw
        if not (reasoning_trace and reasoning_trace.get("selected_columns")):
            print("[Warning] Grammar decoding failed. Mengaktifkan fallback darurat!")
            fallback_cols = candidates[:max(1, min(limit, len(candidates)))] if candidates else []
            fallback_tables = _tables_from_columns(fallback_cols)
            reasoning_trace = {
                "intent": query,
                "required_tables": list(set(fallback_tables)),
                "selected_columns": fallback_cols,
                "join_needed": len(set(fallback_tables)) > 1,
                "nested_needed": False,
                "advanced_aggregation_needed": False
            }
            # Apply heuristic override for nested even in fallback mode
            _fb_nested, _fb_pattern = _infer_nested_from_query(query)
            if _fb_nested:
                reasoning_trace["nested_needed"] = True
                reasoning_trace["nested_pattern"] = _fb_pattern
        columns = list(reasoning_trace["selected_columns"])

        selected_tables = (
            list(reasoning_trace.get("required_tables") or []) if reasoning_trace else []
        )
        if not selected_tables:
            selected_tables = _tables_from_columns(columns)

        # Expand allowed columns for SQL generation:
        # - ensure any columns referenced in reasoning_trace (filters/group/order/aggs) are permitted
        # - ensure FK join key columns are permitted when joining tables
        columns_for_sql = list(columns)
        referenced_cols = _columns_referenced_by_reasoning_trace(reasoning_trace)
        fk_pairs = _join_pairs_for_tables(selected_tables)
        join_key_cols = [c for pair in fk_pairs for c in pair]

        candidate_set = set(candidates)
        to_add = []
        for col in (referenced_cols + join_key_cols):
            if col in candidate_set:
                to_add.append(col)

        seen = set(columns_for_sql)
        for col in to_add:
            if col not in seen:
                columns_for_sql.append(col)
                seen.add(col)

        join_needed = bool(reasoning_trace.get("join_needed")) if isinstance(reasoning_trace, dict) else False
        nested_needed = bool(reasoning_trace.get("nested_needed")) if isinstance(reasoning_trace, dict) else False
        nested_pattern_val = str(reasoning_trace.get("nested_pattern") or "none") if isinstance(reasoning_trace, dict) else "none"

    # =========================
    # Pipeline split: JOIN / NESTED / NO-JOIN
    # =========================
    if disable_decomp:
        if emit_step_trace:
            _emit("[Pipeline Mode] BYPASS NORMALIZATION (disable_decomp=True)")
    else:
        if join_needed:
            if emit_step_trace:
                _emit("[Pipeline Mode] JOIN")
            selected_tables, columns, columns_for_sql = _normalize_join_context(
                selected_tables=selected_tables,
                allowed_tables=allowed_tables,
                columns=columns,
                columns_for_sql=columns_for_sql,
            )
        elif nested_needed:
            # Nested subquery - keep columns from ALL relevant tables (outer + subquery table)
            if emit_step_trace:
                _emit(f"[Pipeline Mode] NESTED ({nested_pattern_val})")
            selected_tables, columns, columns_for_sql = _normalize_nested_context(
                query=query,
                selected_tables=selected_tables,
                allowed_tables=allowed_tables,
                columns=columns,
                columns_for_sql=columns_for_sql,
                nested_pattern=nested_pattern_val,
            )
        else:
            if emit_step_trace:
                _emit("[Pipeline Mode] NO-JOIN")
            selected_tables, columns, columns_for_sql = _normalize_no_join_context(
                query=query,
                selected_tables=selected_tables,
                allowed_tables=allowed_tables,
                columns=columns,
                columns_for_sql=columns_for_sql,
            )

    # Never allow hallucinated columns (not present in db.sql) to reach SQL prompt.
    columns_for_sql = _filter_allowed_columns_by_db_sql_schema(columns_for_sql)
    columns_valid_for_desc = _filter_allowed_columns_by_db_sql_schema(columns)
    selected_desc_block = _build_selected_descriptions(columns_valid_for_desc, include_desc)

    if emit_step_trace:
        preview_n = 10
        preview = ", ".join(columns[:preview_n])
        suffix = " ..." if len(columns) > preview_n else ""
        _emit(f"[Result] Selected columns preview: {preview}{suffix}")

    reasoning_trace_json = ""
    try:
        if reasoning_trace is not None:
            reasoning_trace_json = json.dumps(reasoning_trace, ensure_ascii=False, indent=2)
    except Exception:
        reasoning_trace_json = ""

    if emit_step_trace:
        # Print step-by-step trace (each line printed separately).
        for msg in _step_trace_messages(query, reasoning_trace, "", skip_intro=False):
            _emit(msg)

        _emit_llm_job("SQL generation")
        _emit("[Thinking...] Building SQL query...")
        _emit("[Step 5] Generate a single valid SQL statement")

    sql_final = _generate_sql_with_retry(
        query=query,
        selected_tables=selected_tables,
        allowed_columns=columns_for_sql,
        reasoning_trace=reasoning_trace,
        reasoning_trace_json=reasoning_trace_json,
        selected_desc_block=selected_desc_block,
        sql_max_tokens=sql_max_tokens,
        join_needed=join_needed,
        all_allowed_tables=allowed_tables,
        max_attempts=3,
        inject_all_fewshots=disable_decomp,
    )

    schema_ok, schema_violations = validate_sql_schema_against_db_sql(sql_final)
    if not schema_ok:
        msg = " | ".join(schema_violations) if schema_violations else "(unknown schema violation)"
        print(f"[Schema Invalid] {msg}")
        print("[Schema Invalid] LLM sedang mengulang membuat query (retry 1x)...")

        join_relations_block = _join_relations_block(selected_tables)
        require_join = join_needed and len({t for t in selected_tables if str(t).strip()}) > 1
        schema_guidance = _schema_guidance_for_violations(
            schema_violations or [],
            selected_tables=selected_tables,
        )
        guidance_block = ("\n\nSchema hints (from db.sql):\n" + schema_guidance) if schema_guidance else ""

        _nested_for_retry = bool(reasoning_trace.get("nested_needed")) if isinstance(reasoning_trace, dict) else False
        _npat_for_retry = str(reasoning_trace.get("nested_pattern") or "none") if isinstance(reasoning_trace, dict) else "none"
        _nested_hint = ""
        if _nested_for_retry:
            _nested_hint = (
                f"\n\nSUBQUERY REQUIREMENT: This query requires a subquery (nested_pattern={_npat_for_retry}). "
                "You MUST include (SELECT ...) in the WHERE or HAVING clause. DO NOT substitute with ORDER BY ... LIMIT 1."
            )
        violation_hint = (
            "FATAL ERROR: Your previous SQL hallucinated non-existent columns!\n"
            + "\n".join([f"- {v}" for v in (schema_violations or [])])
            + guidance_block
            + _nested_hint
            + "\n\nCRITICAL FIX RULES:\n"
            + "1. YOU MUST DELETE the invalid hallucinated columns mentioned above.\n"
            + "2. DO NOT guess word translations (e.g., translating 'active' to an 'active' column). Look at the ALLOWED COLUMNS list for the correct database field (like employee_status or exit_date).\n"
            + "3. REPLACE them ONLY with columns explicitly listed in ALLOWED COLUMNS BY TABLE.\n"
            + f"\nYour Previous Invalid SQL:\n{sql_final}\n\n"
            + "Rewrite the SQL correctly now using ONLY valid schema columns."
        )
        prompt_retry = _build_sql_prompt(
            query=query,
            selected_tables=selected_tables,
            allowed_columns=columns_for_sql,
            reasoning_trace_json=reasoning_trace_json,
            selected_desc_block=selected_desc_block,
            join_needed=join_needed,
            violation_hint=violation_hint,
            join_relations_block=join_relations_block,
            require_join=require_join,
            nested_needed=_nested_for_retry,
            nested_pattern=_npat_for_retry,
            adv_agg_needed=bool(reasoning_trace.get("advanced_aggregation_needed")) if isinstance(reasoning_trace, dict) else False,
            inject_all_fewshots=disable_decomp,
        )
        raw_retry = _stream_llm_text(
            prompt_retry,
            max_tokens=sql_max_tokens,
            repeat_penalty=1.1,
            interrupt_message="\n[Interrupted] Memotong generasi LLM untuk perbaikan schema validity.",
        )
        sql_retry = _dedup_boolean_conditions(_clean_sql(raw_retry))
        if sql_retry.strip():
            sql_final = sql_retry
            schema_ok, schema_violations = validate_sql_schema_against_db_sql(sql_final)
            if not schema_ok:
                msg2 = " | ".join(schema_violations) if schema_violations else "(unknown schema violation)"
                print(f"[Schema Invalid] Masih tidak valid setelah retry 1x: {msg2}")

    _append_sql_to_latest_log(sql_final)

    if emit_step_trace:
        _emit("[Final SQL]")
        _emit(sql_final)

    return {
        "raw": output_text.strip(),
        "reasoning_trace": reasoning_trace,
        "reasoning_trace_raw": reasoning_trace_raw.strip(),
        "columns": columns,
        "columns_for_sql": columns_for_sql,
        "columns_csv": ", ".join(columns),
        "sql": sql_final,
        "schema_valid": bool(schema_ok),
        "schema_violations": schema_violations,
        # Breakdown fields: raw SPLADE retrieval (before key-column augmentation)
        "splade_candidates_raw": splade_candidates_raw,
        "allowed_tables": allowed_tables,
    }


# =========================
# 12. CLI entry point
# =========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Query Understanding + SQL generation (SPLADE + LLM)"
    )
    parser.add_argument("--query", type=str, help="User natural language query", required=False)
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Jumlah kandidat top-k dari SPLADE (kolom yang dipakai)",
    )
    parser.add_argument(
        "--top_k_tables",
        type=int,
        default=5,
        help="Jumlah top-k tabel untuk pembatasan kolom opsional",
    )
    parser.add_argument(
        "--restrict",
        action="store_true",
        help="Batasi kolom hanya dari top tables (berdasarkan top_k_tables)",
    )
    parser.add_argument("--limit", type=int, default=10, help="Jumlah kolom relevan yang diambil")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=128,
        help="Maksimal token yang dihasilkan LLM",
    )
    parser.add_argument(
        "--reasoning_max_tokens",
        type=int,
        default=512,
        help="Maksimal token untuk reasoning trace JSON (disarankan >= 512)",
    )
    parser.add_argument(
        "--sql_max_tokens",
        type=int,
        default=512,
        help="Maksimal token untuk generasi SQL",
    )
    parser.add_argument(
        "--splade-only",
        action="store_true",
        help="Hanya tampilkan kandidat kolom dari SPLADE lalu keluar",
    )
    parser.add_argument("--json", action="store_true", help="Output final dalam JSON (kolom + SQL)")
    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Tampilkan reasoning trace (steps + JSON) di terminal",
    )
    parser.add_argument(
        "--show-reasoning-raw",
        action="store_true",
        help="Tampilkan output mentah reasoning trace dari LLM (sebelum parsing JSON)",
    )
    parser.add_argument("--no-desc", action="store_true", help="Jangan sertakan deskripsi kolom ke prompt")
    parser.add_argument(
        "--splade-no-desc",
        action="store_true",
        help="Jangan gunakan deskripsi untuk dokumen SPLADE (schema descriptions)",
    )
    parser.add_argument(
        "--splade-no-table-desc-in-col",
        action="store_true",
        help="Jangan masukkan deskripsi tabel ke dokumen kolom SPLADE",
    )
    parser.add_argument(
        "--static-rules",
        action="store_true",
        help="Aktifkan aturan pemetaan statis kata->tabel (opsional)",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="Jangan gunakan vector store (recompute embeddings)",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=8192,  # [OPT] 8192 sudah cukup; 131072 memboroskan alokasi KV cache RAM/VRAM
        help="Context window (n_ctx) untuk model Llama",
    )
    parser.add_argument("--disable-splade", action="store_true", help="Bypass splade dan gunakan seluruh schema")
    parser.add_argument("--disable-decomp", action="store_true", help="Bypass reasoning trace dan inject semua fewshots")
    parser.add_argument(
        "--disable-both",
        action="store_true",
        help="Kondisi 3 (baseline): Bypass SPLADE dan Reasoning sekaligus",
    )
    parser.add_argument(
        "--show-test",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Jalankan satu query interaktif dan simpan breakdown lengkap (SPLADE + Query Decomposition) "
            "ke file breakdown_test<N>.txt. Nilai N adalah nomor test bebas (dipakai untuk penamaan file). "
            "Gunakan bersama --query \"...\". Contoh: --show-test 5 --query \"Who has the highest salary?\""
        ),
    )
    parser.add_argument(
        "--breakdown-dir",
        type=str,
        default=None,
        help="Direktori untuk menyimpan file breakdown (default: direktori script ini).",
    )
    args = parser.parse_args()

    # --disable-both adalah shortcut untuk keduanya
    if args.disable_both:
        args.disable_splade = True
        args.disable_decomp = True

    if args.disable_splade and args.splade_only:
        print("[Error] Tidak bisa menggunakan --disable-splade dan --splade-only secara bersamaan.")
        import sys
        sys.exit(1)

    user_query = args.query or input("Masukkan query: ")

    globals()["_llm_ctx"] = args.ctx

    if args.splade_only:
        columns = get_splade_candidates(
            user_query,
            top_k=args.top_k,
            top_k_tables=args.top_k_tables,
            restrict_to_top_tables=args.restrict,
            splade_use_desc=not args.splade_no_desc,
            splade_include_table_desc_in_col=not args.splade_no_table_desc_in_col,
            use_vector_store=not args.no_store,
        )
        print("\nKandidat kolom (SPLADE):")
        for column in columns:
            print(column)
    else:
        do_show_test = getattr(args, "show_test", None) is not None
        def _cli_printer(message: str) -> None:
            print(message, flush=True)

        result = ask(
            user_query,
            top_k=args.top_k,
            limit=args.limit,
            max_tokens=args.max_tokens,
            reasoning_max_tokens=args.reasoning_max_tokens,
            sql_max_tokens=args.sql_max_tokens,
            include_desc=not args.no_desc,
            use_static_rules=args.static_rules,
            top_k_tables=args.top_k_tables,
            restrict_to_top_tables=args.restrict,
            splade_use_desc=not args.splade_no_desc,
            splade_include_table_desc_in_col=not args.splade_no_table_desc_in_col,
            use_vector_store=not args.no_store,
            disable_splade=args.disable_splade,
            disable_decomp=args.disable_decomp,
            step_printer=_cli_printer if (args.show_reasoning or args.show_reasoning_raw or do_show_test) else None,
            emit_step_trace=args.show_reasoning or do_show_test,
        )

        if args.show_reasoning_raw:
            print("\n--- Reasoning Trace RAW ---")
            print(result.get("reasoning_trace_raw", ""))

        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif not args.show_reasoning:
            print(result["columns_csv"])
            print("\n--- SQL ---")
            print(result.get("sql", ""))

        # --show-test N: tulis file breakdown lengkap
        if do_show_test:
            import datetime as _dt
            _test_n = args.show_test
            _bd_dir = Path(args.breakdown_dir) if getattr(args, "breakdown_dir", None) else Path(__file__).resolve().parent
            _bd_dir.mkdir(parents=True, exist_ok=True)
            _bd_file = _bd_dir / f"breakdown_test{_test_n:02d}.txt"

            _trace = result.get("reasoning_trace") or {}
            _splade_raw = result.get("splade_candidates_raw", [])
            _allowed_tbls = result.get("allowed_tables", [])
            _violations = result.get("schema_violations") or []

            _lines: List[str] = []
            _lines.append("=" * 70)
            _lines.append(f"BREAKDOWN TEST {_test_n:02d}")
            _lines.append(f"Generated: {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            _lines.append("=" * 70)
            _lines.append("")
            _lines.append("[QUERY]")
            _lines.append(f"  {user_query}")
            _lines.append("")

            # ── SPLADE / Schema Retrieval ──
            _lines.append("-" * 70)
            _lines.append("[SCHEMA RETRIEVAL - SPLADE]")
            _lines.append("-" * 70)
            _lines.append(f"  disable_splade : {args.disable_splade}")
            _lines.append(f"  top_k          : {args.top_k}")
            _lines.append(f"  top_k_tables   : {args.top_k_tables}")
            _lines.append(f"  restrict       : {args.restrict}")
            _lines.append("")
            _lines.append(f"  Allowed Tables ({len(_allowed_tbls)}):")
            for _t in _allowed_tbls:
                _lines.append(f"    - {_t}")
            _lines.append("")
            _lines.append(f"  SPLADE Candidates Raw ({len(_splade_raw)}) [before key-column augmentation]:")
            for _i, _c in enumerate(_splade_raw, 1):
                _lines.append(f"    {_i:3d}. {_c}")
            _lines.append("")
            _final_cols = result.get("columns", [])
            _lines.append(f"  Final Columns After Reasoning ({len(_final_cols)}):")
            for _i, _c in enumerate(_final_cols, 1):
                _lines.append(f"    {_i:3d}. {_c}")
            _lines.append("")

            # ── Query Decomposition / CoT Reasoning ──
            _lines.append("-" * 70)
            _lines.append("[QUERY DECOMPOSITION - CoT REASONING TRACE]")
            _lines.append("-" * 70)
            _lines.append(f"  disable_decomp : {args.disable_decomp}")
            _lines.append("")
            _lines.append(f"  intent                     : {_trace.get('intent', '(none)')}")
            _lines.append(f"  required_tables            : {_trace.get('required_tables', [])}")
            _lines.append(f"  selected_columns           : {_trace.get('selected_columns', [])}")
            _lines.append(f"  join_needed                : {_trace.get('join_needed', False)}")
            _lines.append(f"  nested_needed              : {_trace.get('nested_needed', False)}")
            _lines.append(f"  nested_pattern             : {_trace.get('nested_pattern', 'none')}")
            _lines.append(f"  advanced_aggregation_needed: {_trace.get('advanced_aggregation_needed', False)}")
            _lines.append("")
            _rs = _trace.get("reasoning_steps") or ""
            if _rs.strip():
                import re as _re_rs, textwrap as _tw_rs
                _step_labels = {
                    "1": "Identifikasi output yang diinginkan",
                    "2": "Tentukan strategi query (join/nested/agregasi)",
                    "3": "Pilih tabel dan kolom relevan",
                    "4": "Susun kondisi filter / subquery",
                    "5": "Ringkasan flag reasoning (join/nested/agg)",
                }
                _rs_parts = _re_rs.split(r"(?=S\d+:)", _rs.strip())
                _rs_parts = [p.strip().rstrip(".") for p in _rs_parts if p.strip()]
                _lines.append("  reasoning_steps:")
                for _rp in _rs_parts:
                    _m = _re_rs.match(r"^S(\d+):(.*)$", _rp, _re_rs.DOTALL)
                    if not _m:
                        _lines.append(f"    {_rp}")
                        continue
                    _snum = _m.group(1)
                    _scontent = _m.group(2).strip()
                    _slabel = _step_labels.get(_snum, f"Step {_snum}")
                    _lines.append(f"    [S{_snum}] {_slabel}")
                    _body_ind = "           "
                    for _wl in (_tw_rs.wrap(_scontent, width=68, initial_indent=_body_ind,
                                            subsequent_indent=_body_ind) or [_body_ind + _scontent]):
                        _lines.append(_wl)
            _lines.append("")
            _lines.append("  Reasoning Trace RAW (JSON):")
            _lines.append(result.get("reasoning_trace_raw", "").strip())
            _lines.append("")

            # ── SQL Generation ──
            _lines.append("-" * 70)
            _lines.append("[SQL GENERATION]")
            _lines.append("-" * 70)
            _lines.append(result.get("sql", "").strip())
            _lines.append("")
            _lines.append(f"  schema_valid     : {result.get('schema_valid', False)}")
            if _violations:
                _lines.append("  schema_violations:")
                for _v in _violations:
                    _lines.append(f"    - {_v}")
            _lines.append("")
            _lines.append("=" * 70)

            _bd_file.write_text("\n".join(_lines), encoding="utf-8")
            print(f"\n[BREAKDOWN] Ditulis ke: {_bd_file}")


