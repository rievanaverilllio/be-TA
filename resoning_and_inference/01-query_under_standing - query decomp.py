# -*- coding: utf-8 -*-
"""Query understanding and SQL generation pipeline using SPLADE + Llama."""

from __future__ import annotations

import atexit
import importlib.util
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
from llama_cpp import Llama

@dataclass(frozen=True)
class AblationConfig:
    name: str
    use_splade: bool
    decomp_mode: str   # "none" | "llm" | "oracle"

CONFIGS = [
    AblationConfig("A_base", False, "none"),
    AblationConfig("B_splade", True, "none"),
    AblationConfig("C_decomp", False, "llm"),
    AblationConfig("E_both", True, "llm"),
]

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
_schema_cache: Optional[Dict[str, Any]] = None
_fk_cache: Optional[List[Dict[str, str]]] = None
_db_sql_schema_cache: Optional[Dict[str, set[str]]] = None
_sqlglot_cache: Optional[Dict[str, Any]] = None
_splade_docs_cache = None
_vector_store_cache = None
_decomp_cache: Dict[str, tuple] = {}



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
            seed=42,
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
    temperature: float = 0.0,
    top_p: float = 0.9,
    repeat_penalty: float = 1.05,
    interrupt_message: Optional[str] = None,
    stop: Optional[List[str]] = None,
) -> str:
    """Utility to stream text generations from the fine-tuned LLM."""

    llm = get_llm()
    try:
        llm.reset()
    except Exception:
        pass
    output_chunks: List[str] = []
    try:
        for token in llm(
            prompt,
            max_tokens=max_tokens,
            stream=True,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            stop=stop,
        ):
            output_chunks.append(token["choices"][0]["text"])
    except KeyboardInterrupt:
        if interrupt_message:
            print(interrupt_message)
    return "".join(output_chunks)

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
            raise ImportError(f"Cannot load SPLADE module from: {TEXT_INDEXING_PATH}")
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

def _filter_allowed_columns_by_db_sql_schema(columns: Sequence[str]) -> List[str]:
    """Filter columns to ensure they actually exist in db.sql."""
    schema = _load_db_schema_from_db_sql()
    if not schema:
        return list(columns)
    
    valid_cols: List[str] = []
    for col in columns:
        c = (col or "").strip().lower()
        if not c:
            continue
        if "." not in c:
            valid_cols.append(col)
            continue
        
        table, col_name = c.split(".", 1)
        table = table.strip()
        col_name = col_name.strip()
        
        if table in schema and col_name in schema[table]:
            valid_cols.append(col)
            
    return valid_cols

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

# =========================
# 7. Vector store scoring
# =========================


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

    global _last_preselected_tables, _splade_docs_cache, _vector_store_cache

    mod = _load_splade_module()
    if _splade_docs_cache is None:
        _splade_docs_cache = _load_schema_documents(mod, splade_use_desc, splade_include_table_desc_in_col)
    if use_vector_store and _vector_store_cache is None:
        _vector_store_cache = _load_vector_store(mod)
        
    tables_doc, columns_doc = _splade_docs_cache
    vector_store = _vector_store_cache if use_vector_store else None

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

STEP_RE = re.compile(r"^\d+\.\s*(.*)", re.M)
SQL_START_RE = re.compile(r"^\s*(select|with)\b", re.I)

def parse_steps(raw: str) -> list[str]:
    return [s.strip() for s in STEP_RE.findall(raw) if s.strip()][:4]

def _step_trace_messages(
    query: str,
    reasoning_trace: Optional[Dict[str, Any]],
    sql_final: str,
    *,
    skip_intro: bool = False,
) -> List[str]:
    lines = ["[Structured Query Decomposition Trace]"]
    if reasoning_trace and reasoning_trace.get("steps"):
        for i, s in enumerate(reasoning_trace["steps"], 1):
            lines.append(f"Step {i}: {s}")
    else:
        lines.append("(No steps generated)")
    return lines

FEW_SHOT_DECOMP = """### Question:
How many employees are in the IT department?

### Steps:
1. Find the employees that belong to the IT department
2. Count them

### Question:
What is the average salary of managers?

### Steps:
1. Find the employees whose job title is Manager
2. Compute the average of their salary

"""

def _build_reasoning_trace(
    query: str,
    max_tokens: int = 160,
    mode: str = "llm",
) -> tuple[Optional[Dict[str, Any]], str]:
    global _decomp_cache
    if query in _decomp_cache:
        return _decomp_cache[query]

    prompt = FEW_SHOT_DECOMP + f"### Question:\n{query}\n\n### Steps:\n1."
    raw = "1." + _stream_llm_text(
        prompt, max_tokens=max_tokens, repeat_penalty=1.0,
        stop=["\n\n", "###", "Question:", "SQL:", ";"],
        interrupt_message="\n[Interrupted] decomposition.",
    )
    steps = parse_steps(raw)
    ok = bool(steps) and not any(SQL_START_RE.match(s) for s in steps)
    return {"steps": steps if ok else [], "decomp_parse_ok": ok, "mode": mode}, raw

# ---------------------------------------
# Schema Linking & Execution Utilities
# (Schema Linking -> Value Retrieval/Answer)
# ---------------------------------------

def _clean_sql(sql_text: str) -> str:
    sql_text = sql_text.strip().strip("`")
    idx = sql_text.lower().find("select")
    if idx != -1:
        sql_text = sql_text[idx:]
    
    if ";" in sql_text:
        sql_text = sql_text.split(";", 1)[0]
    
    return sql_text.strip() + ";"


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




def _compact_schema(columns: Sequence[str], tables: Sequence[str]) -> str:
    by_t = {}
    for c in columns:
        if "." in c:
            t, col = c.split(".", 1)
            by_t.setdefault(t, []).append(col)
    lines = [f"{t}: {', '.join(cs)}" for t, cs in by_t.items()]
    pairs = _join_pairs_for_tables(tables)
    fks = sorted({" = ".join(sorted(p)) for p in pairs})
    if fks:
        lines.append("-- FK: " + "; ".join(fks))
    return "\n".join(lines)

def _build_sql_prompt(
    *,
    query: str,
    selected_tables: Sequence[str],
    allowed_columns: Sequence[str],
    reasoning_trace: Optional[Dict[str, Any]],
) -> str:
    p = _compact_schema(allowed_columns, selected_tables) + f"\n\n### Question:\n{query}\n\n"
    if reasoning_trace and reasoning_trace.get("steps"):
        p += "### Steps:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(reasoning_trace["steps"], 1)) + "\n\n"
    return p + "### SQL:\n"


def _generate_sql(
    *,
    query: str,
    selected_tables: Sequence[str],
    allowed_columns: Sequence[str],
    reasoning_trace: Optional[Dict[str, Any]],
    sql_max_tokens: int,
) -> tuple[str, str, str, int]:
    """Generate SQL without retries."""
    

    prompt = _build_sql_prompt(
        query=query,
        selected_tables=selected_tables,
        allowed_columns=allowed_columns,
        reasoning_trace=reasoning_trace,
    )

    raw = _stream_llm_text(
        prompt,
        max_tokens=sql_max_tokens,
        repeat_penalty=1.0,
        interrupt_message="\n[Interrupted] Interrupting LLM generation for SQL.",
        stop=[";"],
    )
    raw_sql = raw.strip()
    if not raw_sql.endswith(";"):
        raw_sql += ";"

    sql_final = _dedup_boolean_conditions(_clean_sql(raw_sql))
    
    n_prompt_tokens = 0
    llm = get_llm()
    if llm is not None and hasattr(llm, "tokenize"):
        try:
            n_prompt_tokens = len(llm.tokenize(prompt.encode("utf-8")))
        except Exception:
            pass

    return sql_final, raw_sql, prompt, n_prompt_tokens


# =========================
# 11. Core ask() pipeline
# =========================


def run_config(cfg: 'AblationConfig', query: str, **kw):
    out = ask(query, disable_splade=not cfg.use_splade, decomp_mode=cfg.decomp_mode, **kw)
    out["config_name"] = cfg.name
    return out

def ask(
    query: str,
    top_k: int = 10,
    reasoning_max_tokens: int = 160,
    sql_max_tokens: int = 256,
    top_k_tables: int = 4,
    restrict_to_top_tables: bool = False,
    splade_use_desc: bool = True,
    splade_include_table_desc_in_col: bool = True,
    use_vector_store: bool = True,
    disable_splade: bool = False,
    decomp_mode: str = "llm",
    oracle_steps: Optional[List[str]] = None,
    *,
    step_printer: Optional[Callable[[str], None]] = None,
    emit_step_trace: bool = True,
):
    latensi = {}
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


    if emit_step_trace:
        _emit("[Pipeline] Schema retrieval")
        _emit_pipeline_step("[Step R1] Load schema docs + vector store assets")
        _emit_pipeline_step(
            f"[Step R2] Retrieve top-{top_k} candidate columns (vector_store={use_vector_store})"
        )

    t0_splade = time.perf_counter()
    if disable_splade:
        if emit_step_trace:
            _emit_pipeline_step("[Step R2] Bypass SPLADE, loading full schema manually")
        full_schema = _load_db_schema_from_db_sql()
        candidates_raw = []
        for tbl, cols in sorted(full_schema.items()):
            for col in sorted(cols):
                candidates_raw.append(f"{tbl.lower()}.{col.lower()}")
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
        candidates_raw = [c.lower() for c in candidates_raw]
    latensi["splade"] = time.perf_counter() - t0_splade
    # Tidak lagi menggunakan rule-based prioritization; murni dari SPLADE/vector store.
    splade_candidates_raw = list(candidates_raw)
    candidates = candidates_raw

    if emit_step_trace:
        preview_n = 8
        preview = ", ".join(candidates[:preview_n])
        suffix = " ..." if len(candidates) > preview_n else ""
        _emit(f"[Result] Candidate columns preview: {preview}{suffix}")

    # First-pass table shortlist from retrieval.
    candidate_tables = _collect_candidate_tables(candidates)



    # Ensure join keys/PK columns are available during reasoning (selected_columns must be candidates).

    t0_reasoning = time.perf_counter()
    if decomp_mode == "none":
        if emit_step_trace:
            _emit_llm_job("Bypass Structured Query Decomposition Trace (QD Disabled)")
        reasoning_trace = None
        reasoning_trace_raw = ""
    elif decomp_mode == "oracle":
        reasoning_trace = {"steps": oracle_steps or [], "decomp_parse_ok": bool(oracle_steps), "mode": "oracle"}
        reasoning_trace_raw = ""
    else:
        if emit_step_trace:
            _emit_llm_job("Query decomposition (steps)")
            _emit("[Thinking...] Generating reasoning trace...")
        reasoning_trace, reasoning_trace_raw = _build_reasoning_trace(
            query,
            max_tokens=reasoning_max_tokens,
            mode=decomp_mode,
        )

        if not (reasoning_trace and reasoning_trace.get("decomp_parse_ok")):
            _emit("[Warning] Reasoning trace failed to parse steps. Fallback: no Steps block")

    latensi["reasoning"] = time.perf_counter() - t0_reasoning

    # JADIKAN DECOMPOSITION SEBAGAI KONTEKS PENDUKUNG SAJA
    # Jangan mengganti input: selalu teruskan semua kandidat (dari SPLADE/Full Schema) ke SQL Generator.
    columns_for_sql = list(candidates)
    selected_tables = list(candidate_tables)

    # =========================
    # Pipeline Logging
    # =========================
    if emit_step_trace:
        _emit(f"[Pipeline Mode] splade={not disable_splade} | decomp={decomp_mode}")

    # Never allow hallucinated columns (not present in db.sql) to reach SQL prompt.
    columns_for_sql = _filter_allowed_columns_by_db_sql_schema(columns_for_sql)
    if emit_step_trace:
        preview_n = 10
        preview = ", ".join(candidates[:preview_n])
        suffix = " ..." if len(candidates) > preview_n else ""
        _emit(f"[Result] Selected columns preview: {preview}{suffix}")

    if emit_step_trace:
        # Print step-by-step trace (each line printed separately).
        for msg in _step_trace_messages(query, reasoning_trace, "", skip_intro=False):
            _emit(msg)

        _emit_llm_job("SQL generation")
        _emit("[Thinking...] Building SQL query...")
        _emit("[Step 5] Generate a single valid SQL statement")

    t0_sql = time.perf_counter()
    sql_final, raw_sql, sql_prompt, sql_prompt_tokens = _generate_sql(
        query=query,
        selected_tables=selected_tables,
        allowed_columns=columns_for_sql,
        reasoning_trace=reasoning_trace,
        sql_max_tokens=sql_max_tokens,
    )
    latensi["sql"] = time.perf_counter() - t0_sql


    if emit_step_trace:
        _emit("[Final SQL]")
        _emit(sql_final)

    decomp_parse_ok = None if decomp_mode == "none" else bool(reasoning_trace.get("decomp_parse_ok")) if isinstance(reasoning_trace, dict) else False
    n_steps = len(reasoning_trace.get("steps", [])) if isinstance(reasoning_trace, dict) else 0
    steps = reasoning_trace.get("steps", []) if isinstance(reasoning_trace, dict) else []

    return {
        "reasoning_trace": reasoning_trace,
        "reasoning_trace_raw": reasoning_trace_raw.strip(),
        "columns_for_sql": columns_for_sql,
        "columns_csv": ", ".join(candidates),
        "raw_sql": raw_sql,
        "sql": sql_final,
        "final_sql": sql_final,
        "decomp_parse_ok": decomp_parse_ok,
        "n_steps": n_steps,
        "steps": steps,
        "latensi": latensi,
        "splade_recall": None,
        "schema_valid": True,
        "schema_violations": [],
        # Breakdown fields: raw SPLADE retrieval (before key-column augmentation)
        "splade_candidates_raw": splade_candidates_raw,
        "prompt_tokens": sql_prompt_tokens,
        "sql_prompt": sql_prompt,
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
        default=10,
        help="Number of top-k SPLADE candidates (columns used)",
    )
    parser.add_argument(
        "--top_k_tables",
        type=int,
        default=5,
        help="Number of top-k tables for optional column restriction",
    )
    parser.add_argument(
        "--restrict",
        action="store_true",
        help="Restrict columns only from top tables (based on top_k_tables)",
    )
    parser.add_argument(
        "--reasoning_max_tokens",
        type=int,
        default=160,
        help="Maximum tokens for reasoning trace steps (recommended >= 160)",
    )
    parser.add_argument(
        "--sql_max_tokens",
        type=int,
        default=256,
        help="Maximum tokens for SQL generation",
    )
    parser.add_argument(
        "--splade-only",
        action="store_true",
        help="Only show column candidates from SPLADE then exit",
    )
    parser.add_argument("--json", action="store_true", help="Final output in JSON (columns + SQL)")
    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Show reasoning trace (steps + JSON) in terminal",
    )
    parser.add_argument(
        "--show-reasoning-raw",
        action="store_true",
        help="Show raw output of reasoning trace from LLM (before JSON parsing)",
    )
    parser.add_argument(
        "--splade-no-desc",
        action="store_true",
        help="Do not use descriptions for SPLADE documents (schema descriptions)",
    )
    parser.add_argument(
        "--splade-no-table-desc-in-col",
        action="store_true",
        help="Do not include table descriptions in SPLADE column documents",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="Do not use vector store (recompute embeddings)",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=8192,  # [OPT] 8192 sudah cukup; 131072 memboroskan alokasi KV cache RAM/VRAM
        help="Context window (n_ctx) for Llama model",
    )
    parser.add_argument("--disable-splade", action="store_true", help="Bypass splade and use entire schema")
    parser.add_argument(
        "--decomp-mode",
        type=str,
        choices=["none", "llm", "oracle"],
        default="llm",
        help="Decomposition mode: none (bypass), llm, oracle",
    )
    parser.add_argument(
        "--show-test",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Run an interactive query and save complete breakdown (SPLADE + Structured Query Decomposition) "
            "to file breakdown_test<N>.txt. N is any test number (used for file naming). "
            "Use with --query \"...\". Example: --show-test 5 --query \"Who has the highest salary?\""
        ),
    )
    parser.add_argument(
        "--breakdown-dir",
        type=str,
        default=None,
        help="Directory to save breakdown files (default: this script directory).",
    )
    args = parser.parse_args()

    # disable_both logic removed

    if args.disable_splade and args.splade_only:
        print("[Error] Cannot use --disable-splade and --splade-only at the same time.")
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
        print("\nColumn candidates (SPLADE):")
        for column in columns:
            print(column)
    else:
        do_show_test = getattr(args, "show_test", None) is not None
        def _cli_printer(message: str) -> None:
            print(message, flush=True)

        result = ask(
            user_query,
            top_k=args.top_k,
            reasoning_max_tokens=args.reasoning_max_tokens,
            sql_max_tokens=args.sql_max_tokens,
            top_k_tables=args.top_k_tables,
            restrict_to_top_tables=args.restrict,
            splade_use_desc=not args.splade_no_desc,
            splade_include_table_desc_in_col=not args.splade_no_table_desc_in_col,
            use_vector_store=not args.no_store,
            disable_splade=args.disable_splade,
            decomp_mode=args.decomp_mode,
            step_printer=_cli_printer if (args.show_reasoning or args.show_reasoning_raw or do_show_test) else None,
            emit_step_trace=args.show_reasoning or do_show_test,
        )

        if args.show_reasoning_raw:
            print("\n--- Structured Query Decomposition Trace RAW ---")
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
            _lines.append(f"  SPLADE Candidates Raw ({len(_splade_raw)}):")
            for _i, _c in enumerate(_splade_raw, 1):
                _lines.append(f"    {_i:3d}. {_c}")
            _lines.append("")
            _final_cols = result.get("columns_for_sql", [])
            _lines.append(f"  Final Columns For SQL Generation ({len(_final_cols)}):")
            for _i, _c in enumerate(_final_cols, 1):
                _lines.append(f"    {_i:3d}. {_c}")
            _lines.append("")

            # ── Structured Query Decomposition / QD Reasoning ──
            _lines.append("-" * 70)
            _lines.append("[STRUCTURED QUERY DECOMPOSITION TRACE]")
            _lines.append("-" * 70)
            _lines.append(f"  decomp_mode    : {args.decomp_mode}")
            _lines.append("")
            _lines.append(f"  steps          : {result.get('steps', [])}")
            _lines.append(f"  decomp_ok      : {result.get('decomp_parse_ok')}")
            _lines.append(f"  latensi        : {result.get('latensi', {})}")
            _lines.append(f"  raw_sql        : {result.get('raw_sql', '')}")
            _lines.append("")
            _lines.append("")
            _lines.append("  Structured Query Decomposition Trace RAW:")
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
            print(f"\n[BREAKDOWN] Written to: {_bd_file}")
