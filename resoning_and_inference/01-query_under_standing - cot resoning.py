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
MODEL_PATH = Path(r"D:\Vann\TA (SKRIPSI)\Project\text2sql-cot\gguf-van\merged-llama3-instruct-sql.Q8_0.gguf")
BASE = Path(__file__).resolve().parents[1]
DB_SQL_PATH = BASE / "db.sql"
TEXT_INDEXING_PATH = BASE / "pre-processing-model" / "04-text_indexing.py"
SCHEMA_DESC_DIR = BASE / "pre-processing-model" / "03-schema-description"
VECTOR_STORE_DIR = BASE / "pre-processing-model" / ".vector_store"

# ====================================
# BLOK 1: FINE-TUNING (MODEL LIFECYCLE)
# Training Dataset → LLM Fine Tuned → Runtime Loader
# ====================================
_llm: Optional[Llama] = None
_llm_ctx = 4096  # default context size (can be overridden by CLI)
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
        "required": ["intent", "required_tables", "selected_columns", "join_needed", "nested_needed", "advanced_aggregation_needed"],
        "properties": {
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
            "advanced_aggregation_needed": {"type": "boolean"}
        }
    }


# ===============================================
# BLOK 2: PRE-PROCESSING (SCHEMA & INDEXING ASSETS)
# Database Schema → Schema Description → Embedding → Text Indexing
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
            n_threads=8,
            n_batch=2048,
            use_mlock=True,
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
    """Load the SPLADE helper module on demand."""

    global _splade_mod
    if _splade_mod is None:
        spec = importlib.util.spec_from_file_location("text_indexing_module", str(TEXT_INDEXING_PATH))
        if spec is None or spec.loader is None:
            raise ImportError(f"Tidak bisa memuat modul SPLADE dari: {TEXT_INDEXING_PATH}")
        _splade_mod = importlib.util.module_from_spec(spec)
        sys.modules["text_indexing_module"] = _splade_mod
        spec.loader.exec_module(_splade_mod)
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
    query_emb = mod.embed_text([query], mod.tokenizer, mod.model)[0]
    table_index = {meta["table"]: idx for idx, meta in enumerate(vector_store.tables_meta)}

    table_scores = []
    for table in tables_doc:
        idx = table_index.get(table["table"])
        if idx is None:
            continue
        emb = vector_store.table_embeddings[idx]
        score = _cosine_similarity(query_emb, emb)
        table_scores.append({"table": table["table"], "score": score})
    top_tables = sorted(table_scores, key=lambda item: item["score"], reverse=True)[:top_k_tables]
    allowed_tables = {entry["table"] for entry in top_tables}

    column_embeddings = {
        (meta["table"], meta["column"]): vector_store.column_embeddings[idx]
        for idx, meta in enumerate(vector_store.columns_meta)
    }
    column_scores = []
    for column in columns_doc:
        if restrict_to_top_tables and column["table"] not in allowed_tables:
            continue
        embedding = column_embeddings.get((column["table"], column["column"]))
        if embedding is None:
            continue
        score = _cosine_similarity(query_emb, embedding)
        column_scores.append(
            {"table": column["table"], "column": column["column"], "score": score}
        )
    ranked_columns = sorted(column_scores, key=lambda item: item["score"], reverse=True)[:top_k]
    return [f"{entry['table']}.{entry['column']}" for entry in ranked_columns]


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
        # Also store top tables for later use as allowed_tables.
        query_emb = mod.embed_text([query], mod.tokenizer, mod.model)[0]
        table_index = {meta["table"]: idx for idx, meta in enumerate(vector_store.tables_meta)}

        table_scores = []
        for table in tables_doc:
            idx = table_index.get(table["table"])
            if idx is None:
                continue
            emb = vector_store.table_embeddings[idx]
            score = _cosine_similarity(query_emb, emb)
            table_scores.append({"table": table["table"], "score": score})
        _last_preselected_tables = [
            item["table"]
            for item in sorted(table_scores, key=lambda x: x["score"], reverse=True)[:top_k_tables]
        ]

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
# Query User → LLM Fine Tuned → Query Understanding → Schema Linking
# → Value Retrieval Execution → Answer ↔ Validation
# ===========================================

# -------------------------------
# Query Understanding Utilities
# (Query User → Query Understanding)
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
You are a Text-to-SQL planner.
Produce exactly one JSON object.

Planning rules:
- Select up to {limit} columns in selected_columns.
- Keep selected_columns as exact items from CANDIDATE COLUMNS.
- Keep required_tables as exact items from ALLOWED TABLES.
- CRITICAL: Set join_needed=false if all selected_columns belong to the EXACT SAME table.
- CRITICAL: Set join_needed=true ONLY if selected_columns come from DIFFERENT tables.
- CRITICAL: Set nested_needed=true ONLY if the query requires a subquery or nested query (e.g., WHERE col = (SELECT MAX...), IN (SELECT ...)).
- CRITICAL: Set advanced_aggregation_needed=true ONLY if the query requires advanced aggregation (e.g., HAVING clause, multi-level aggregations).

Few-shot example 1:
Query: Count active users per city.
Output:
{{
  "intent": "Count active users by city",
  "required_tables": ["users"],
  "selected_columns": ["users.city", "users.status"],
  "join_needed": false,
  "nested_needed": false,
  "advanced_aggregation_needed": false
}}

Few-shot example 2:
Query: Show book titles and author names.
Output:
{{
  "intent": "List books with author names",
  "required_tables": ["books", "authors"],
  "selected_columns": ["books.title", "authors.author_name", "books.author_id", "authors.id"],
  "join_needed": true,
  "nested_needed": false,
  "advanced_aggregation_needed": false
}}

Few-shot example 3:
Query: Find the user with the highest salary.
Output:
{{
  "intent": "Find user with maximum salary",
  "required_tables": ["users"],
  "selected_columns": ["users.name", "users.salary"],
  "join_needed": false,
  "nested_needed": true,
  "advanced_aggregation_needed": false
}}

USER QUERY:
{query}

ALLOWED TABLES:
{allowed_tables_str}

CANDIDATE COLUMNS:
{candidates_str}

{feedback_block}
Return one JSON object only.
"""

def _normalize_reasoning_trace(
    trace: Dict[str, Any],
    *,
    candidates: Sequence[str],
    candidate_tables: Sequence[str],
    limit: int,
) -> Dict[str, Any]:
    candidate_map = {str(c).strip().lower(): str(c).strip() for c in (candidates or []) if str(c).strip()}
    table_map = {str(t).strip().lower(): str(t).strip() for t in (candidate_tables or []) if str(t).strip()}

    selected_columns = [candidate_map.get(str(col).strip().lower(), "") for col in trace.get("selected_columns", [])]
    selected_columns = [c for c in selected_columns if c]

    required_tables = [table_map.get(str(tbl).strip().lower(), "") for tbl in trace.get("required_tables", [])]
    required_tables = [t for t in required_tables if t]

    sanitized = {
        "intent": str(trace.get("intent") or "").strip(),
        "required_tables": required_tables,
        "selected_columns": selected_columns,
        "join_needed": trace.get("join_needed"),
        "nested_needed": trace.get("nested_needed"),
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
# (Schema Linking → Value Retrieval/Answer)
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

    # For NO-JOIN, give the model the full schema of the primary table.
    # This improves exact column choice without allowing cross-table leakage.
    primary_schema_cols = _all_schema_columns_for_table(primary) if primary else []
    columns_1 = _rank_columns_for_no_join(query, primary, primary_schema_cols or _keep_only_table(columns))
    columns_for_sql_1 = _rank_columns_for_no_join(query, primary, primary_schema_cols or _keep_only_table(columns_for_sql))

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


def _clean_sql(sql_text: str) -> str:
    sql_text = sql_text.strip().strip("`")
    lines = [line.strip() for line in sql_text.splitlines() if line.strip()]
    statement: List[str] = []
    in_statement = False
    for line in lines:
        lowered = line.lower()
        if not in_statement and lowered.startswith("select"):
            in_statement = True
        if in_statement:
            if lowered.startswith("select") and statement:
                break
            if line.startswith("```"):
                break
            statement.append(line)
            if line.endswith(";"):
                break
    cleaned = " ".join(statement).strip() or sql_text
    cleaned = cleaned.strip("`")
    if ";" in cleaned:
        cleaned = cleaned.split(";", 1)[0].strip() + ";"
    lowered_all = cleaned.lower()
    first = lowered_all.find("select")
    if first != -1:
        second = lowered_all.find("select", first + 6)
        if second != -1:
            cleaned = cleaned[:second].rstrip()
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

        parts = re.split(r"\s+(OR|AND)\s+", where_body, flags=re.IGNORECASE)
        if not parts:
            return sql

        def normalize(condition: str) -> str:
            return re.sub(r"\s+", " ", condition.strip()).lower()

        seen = set()
        conditions: List[str] = []
        connectors: List[str] = []

        first_condition = parts[0].strip()
        if first_condition:
            conditions.append(first_condition)
            seen.add(normalize(first_condition))

        index = 1
        while index + 1 < len(parts):
            connector = parts[index]
            condition = parts[index + 1].strip()
            normalized = normalize(condition)
            if condition and normalized not in seen:
                connectors.append(connector.upper())
                conditions.append(condition)
                seen.add(normalized)
            index += 2

        if not conditions:
            return sql

        rebuilt = conditions[0]
        for idx, condition in enumerate(conditions[1:]):
            rebuilt += f" {connectors[idx]} {condition}"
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

    violation_block = ""
    if violation_hint.strip():
        violation_block = f"""
    IMPORTANT: Your previous output violated constraints:
    {violation_hint.strip()}
    Fix it now.
    """

    return f"""
You are a Text-to-SQL generator for a constrained schema.

Produce one SQL statement that answers the user query.

Generation rules:
1. Return only SQL text.
2. Use tables from this list: {tables_str}.
3. Use columns from this list: {cols_str}.
4. Keep every column fully qualified with table name or canonical alias.
5. Use canonical aliases exactly as listed:
{canonical_alias_block}
6. Keep SQL structure simple and aligned with query intent.
7. Add WHERE, GROUP BY, ORDER BY, LIMIT when requested by intent.
8. Keep JOIN conditions aligned with the provided foreign keys.
9. If reasoning trace has nested_needed=true, you MUST use a subquery. If false, try to avoid subqueries.
10. If reasoning trace has advanced_aggregation_needed=true, you will likely need a HAVING clause or complex group conditions.

{join_policy}
{join_required_block}
{extra_hard}
{violation_block}

Few-shot example 1:
Query: List first and last name of employees.
SQL: SELECT ed.first_name, ed.last_name FROM employee_data AS ed;

Few-shot example 2:
Query: Show employee names with engagement score.
SQL: SELECT ed.first_name, ed.last_name, ee.engagement_score FROM employee_data AS ed JOIN employee_engagement AS ee ON ee.employee_id = ed.emp_id;

ALLOWED JOIN RELATIONSHIPS:
{join_relations_block or '(none)'}

ALLOWED COLUMNS BY TABLE:
{cols_by_table or '(none)'}

REASONING TRACE (JSON):
{reasoning_trace_json}

COLUMN INFORMATION:
{selected_desc_block}

CRITICAL INSTRUCTIONS - AVOID FATAL ERRORS:
1. STRICT SCHEMA ENFORCEMENT: You are STRICTLY FORBIDDEN from inventing or guessing column names. If a column is NOT explicitly listed in ALLOWED COLUMNS BY TABLE, DO NOT write it in the SELECT, WHERE, GROUP BY, or ORDER BY clauses.
2. NO STATUS HALLUCINATION: NEVER invent columns like 'active', 'is_active', or 'status' just because the user asks for "active employees". Read the COLUMN INFORMATION to find the actual column (e.g., 'employee_status' or 'exit_date') and use exactly that.
3. DO NOT copy columns from the few-shot examples! Use strictly what is provided in the schema context.
4. NEVER guess join keys. You MUST use the exact ON clauses provided in ALLOWED JOIN RELATIONSHIPS.
5. If the query asks for "recent/latest", apply ORDER BY [date_column] DESC. If it asks for "top X" or "list 10", append the LIMIT clause.

USER QUERY:
{query}

Return one SQL statement.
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
    join_needed: bool,
    max_attempts: int = 3,
) -> str:
    """Generate SQL and retry if it violates critical join/table constraints."""

    allowed_table_set = {t.strip() for t in selected_tables if str(t).strip()}
    violations: List[str] = []
    last_raw = ""

    join_relations_block = _join_relations_block(selected_tables)
    require_join = join_needed and len({t for t in selected_tables if str(t).strip()}) > 1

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
        )

        last_raw = _stream_llm_text(
            prompt,
            max_tokens=sql_max_tokens,
            repeat_penalty=1.1,
            interrupt_message="\n[Interrupted] Memotong generasi LLM untuk SQL.",
        )
        sql_final = _dedup_boolean_conditions(_clean_sql(last_raw))

        attempt_violations: List[str] = []
        if not _paren_balance_ok(sql_final):
            attempt_violations.append("Unbalanced parentheses detected.")
        if _looks_dangling_in(sql_final):
            attempt_violations.append("Dangling IN (...) clause detected.")

        if not join_needed and _sql_contains_join(sql_final):
            attempt_violations.append("Found JOIN but join_needed=false.")

        if require_join and not _sql_contains_join(sql_final):
            attempt_violations.append("Missing JOIN but multiple tables are required.")

        unknown_cols = _unknown_qualified_columns(sql_final, allowed_columns)
        if unknown_cols:
            attempt_violations.append(
                "Referenced columns not in allowed list: " + ", ".join(unknown_cols[:12])
            )

        referenced_tables = _extract_table_tokens_from_sql(sql_final)
        if referenced_tables and allowed_table_set:
            bad_tables = [t for t in referenced_tables if t not in allowed_table_set]
            if bad_tables:
                attempt_violations.append(
                    "Referenced tables not in allowed list: " + ", ".join(sorted(set(bad_tables)))
                )

        # If join_needed=false, also ensure only one distinct FROM/JOIN table.
        if not join_needed and referenced_tables:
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
    reasoning_max_tokens: int = 768,
    sql_max_tokens: int = 512,
    include_desc: bool = True,
    use_static_rules: bool = False,
    top_k_tables: int = 5,
    restrict_to_top_tables: bool = False,
    splade_use_desc: bool = True,
    splade_include_table_desc_in_col: bool = True,
    use_vector_store: bool = True,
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

    # =========================
    # Pipeline split: NO-JOIN vs JOIN
    # =========================
    if join_needed:
        if emit_step_trace:
            _emit("[Pipeline Mode] JOIN")
        selected_tables, columns, columns_for_sql = _normalize_join_context(
            selected_tables=selected_tables,
            allowed_tables=allowed_tables,
            columns=columns,
            columns_for_sql=columns_for_sql,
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
        max_attempts=3,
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

        violation_hint = (
            "FATAL ERROR: Your previous SQL hallucinated non-existent columns!\n"
            + "\n".join([f"- {v}" for v in (schema_violations or [])])
            + guidance_block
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
        default=768,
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
        help="Aktifkan aturan pemetaan statis kata→tabel (opsional)",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="Jangan gunakan vector store (recompute embeddings)",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=131072,
        help="Context window (n_ctx) untuk model Llama",
    )
    args = parser.parse_args()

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
            step_printer=_cli_printer if (args.show_reasoning or args.show_reasoning_raw) else None,
            emit_step_trace=args.show_reasoning,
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


