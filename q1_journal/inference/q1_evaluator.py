# -*- coding: utf-8 -*-
"""
q1_evaluator.py
---------------
Evaluator untuk kebutuhan data publikasi Jurnal Q1.

Mengumpulkan data lengkap per-pipeline per-query:
  1. Per-stage latency  (SPLADE / Reasoning / SQL Gen / Total)
  2. SPLADE Retrieval Quality  (Table Recall, Column Recall@K)
  3. CoT Reasoning Quality  (heuristic override, retry count, flags)
  4. SQL Self-Correction  (violation types, correction triggered)
  5. Execution Accuracy (EX)  via PostgreSQL
  6. Ablation Study: semua 4 mode dalam satu run

Output:
  - q1_results/q1_eval_{mode}_{timestamp}.jsonl  (raw per-query)
  - q1_results/q1_eval_all_{timestamp}.csv        (tabular, semua mode)
  - q1_results/q1_summary_{timestamp}.json        (agregat metrik)

Usage:
  python q1_evaluator.py                          # semua 4 mode, 60 tests (auto-resume)
  python q1_evaluator.py --test 1                 # satu test, semua mode
  python q1_evaluator.py --mode cot_splade        # satu mode saja
  python q1_evaluator.py --no-resume              # force re-run (tidak skip yang sudah ada)
  python q1_evaluator.py --fresh                  # hapus output lalu mulai dari awal
  python q1_evaluator.py --no-exec                # skip koneksi DB (EX = null)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# =============================================================================
# Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GROUNDTRUTH_PATH = PROJECT_ROOT / "test-growntruth" / "growntruth" / "growntruth_type.txt"
INFERENCE_SCRIPT = PROJECT_ROOT / "resoning_and_inference" / "01-query_under_standing - cot resoning.py"
RESULTS_DIR = PROJECT_ROOT / "q1_results"

# =============================================================================
# PostgreSQL credentials (sama seperti api_server.py)
# Bisa di-override via environment variable.
# =============================================================================
PG_HOST     = os.environ.get("PG_HOST",     "localhost")
PG_PORT     = int(os.environ.get("PG_PORT", "5432"))
PG_USER     = os.environ.get("PG_USER",     "postgres")
PG_PASSWORD = os.environ.get("PG_PASSWORD", "4umarbinabdulaziz")
PG_DATABASE = os.environ.get("PG_DATABASE", "llm_text_to_sql")
PG_SCHEMA   = os.environ.get("PG_SCHEMA",   "public")

# =============================================================================
# Mode definitions (4 ablation conditions)
# =============================================================================
ALL_MODES = ["cot_splade", "only_cot", "only_splade", "baseline"]

MODE_FLAGS: Dict[str, Dict[str, bool]] = {
    "cot_splade":  {"disable_splade": False, "disable_decomp": False},  # Full pipeline
    "only_cot":    {"disable_splade": True,  "disable_decomp": False},  # CoT only (no SPLADE)
    "only_splade": {"disable_splade": False, "disable_decomp": True},   # SPLADE only (no CoT)
    "baseline":    {"disable_splade": True,  "disable_decomp": True},   # Neither
}

# =============================================================================
# Data structures
# =============================================================================

@dataclass
class GroundTruthItem:
    test_id: int
    question: str
    gold_sql: str
    difficulty_type: str = "Unknown"


@dataclass
class EvalRecord:
    """29-kolom record untuk satu test case + satu mode."""
    # Identitas
    test_id:           int    = 0
    mode:              str    = ""
    difficulty_type:   str    = ""
    nl_query:          str    = ""
    gold_sql:          str    = ""
    pred_sql:          str    = ""

    # Latency (detik)
    splade_latency_s:    float = 0.0
    reasoning_latency_s: float = 0.0
    sql_gen_initial_latency_s: float = 0.0
    sql_gen_correction_latency_s: float = 0.0
    sql_gen_latency_s:   float = 0.0
    total_latency_s:     float = 0.0

    # SPLADE retrieval quality
    splade_candidate_count: int   = 0
    table_recall_hit:       bool  = False   # semua gold tables ⊆ allowed_tables
    col_recall_at_k:        float = 0.0     # fraksi gold columns di splade_candidates_raw

    # Gold SQL characteristics
    join_needed_gold:      bool = False
    nested_needed_gold:    bool = False
    has_aggregation_gold:  bool = False

    # CoT reasoning predictions
    join_needed_pred:          bool  = False
    nested_needed_pred:        bool  = False
    nested_pattern_pred:       str   = "none"
    advanced_aggregation_pred: bool  = False
    heuristic_override_triggered: bool = False
    reasoning_retry_count:     int   = 0

    # SQL generation & self-correction
    sql_initial_schema_valid:  bool  = False
    self_correction_triggered: bool  = False
    schema_violation_count:    int   = 0
    schema_violation_types:    str   = ""    # pipe-separated strings

    # Execution Accuracy
    pred_sql_exec_ok:  Optional[bool] = None   # None = DB tidak tersedia
    gold_sql_exec_ok:  Optional[bool] = None
    execution_match:   Optional[bool] = None   # PRIMARY METRIC

    # Internal
    error:             str = ""


# =============================================================================
# Ground Truth Parser
# =============================================================================

def _is_valid_sql_start(line: str) -> bool:
    stripped = line.strip()
    lowered = stripped.lower()
    if not lowered.startswith("select"):
        return False
    after_select = stripped[6:].lstrip()
    if not after_select:
        return False
    prose_starts = ("-", "#", "*", "Note", "note", "Step", "step",
                    "The", "the", "We", "we", "This", "this",
                    "To", "to", "In", "//", "/*")
    return not after_select.startswith(prose_starts)


def _clean_sql(sql_text: str) -> str:
    sql_text = (sql_text or "").strip().strip("`")
    lines = [line.rstrip() for line in sql_text.splitlines() if line.strip()]
    statement: List[str] = []
    in_statement = False
    for line in lines:
        lowered = line.strip().lower()
        if not in_statement:
            if lowered.startswith("select") and _is_valid_sql_start(line.strip()):
                in_statement = True
            else:
                continue
        if in_statement:
            if lowered.startswith("select") and statement and _is_valid_sql_start(line.strip()):
                break
            if line.strip().startswith("```"):
                break
            if statement and line.strip().startswith(("#", "Note:", "note:", "--", "/*", "Step", "step")):
                break
            statement.append(line.strip())
            if line.strip().endswith(";"):
                break
    cleaned = " ".join(statement).strip() if statement else sql_text
    if not cleaned:
        return ""
    if ";" in cleaned:
        cleaned = cleaned.split(";", 1)[0].strip() + ";"
    elif not cleaned.endswith(";"):
        cleaned += ";"
    return cleaned


def parse_groundtruth(path: Path) -> List[GroundTruthItem]:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"^(?:===\s*(.*?)\s*===|TEST\s+(\d+)\s*)$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError(f"No TEST blocks found in {path}")

    items: List[GroundTruthItem] = []
    current_type = "Unknown"
    for idx, match in enumerate(matches):
        if match.group(1) is not None:
            current_type = match.group(1).strip()
            continue

        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[start:end].strip()
        test_id = int(match.group(2))

        q_match = re.search(r"^question:\s*(.+)$", block, flags=re.MULTILINE | re.IGNORECASE)
        if not q_match:
            continue
        question = q_match.group(1).strip()

        sql_match = re.search(r"^(?:sql|answer):\s*(.*)$", block, flags=re.MULTILINE | re.IGNORECASE)
        if not sql_match:
            continue
        sql_start = sql_match.end()
        sql_first_line = sql_match.group(1)
        sql_rest = block[sql_start:]
        gold_sql = _clean_sql((sql_first_line + "\n" + sql_rest).strip())

        items.append(GroundTruthItem(
            test_id=test_id,
            question=question,
            gold_sql=gold_sql,
            difficulty_type=current_type,
        ))
    return items


# =============================================================================
# Gold SQL Analysis
# =============================================================================

def _sql_has_join(sql: str) -> bool:
    return bool(re.search(r"\bjoin\b", sql, re.IGNORECASE))

def _sql_has_subquery(sql: str) -> bool:
    return bool(re.search(r"\(\s*select\b", sql, re.IGNORECASE))

def _sql_has_aggregation(sql: str) -> bool:
    return bool(re.search(r"\b(group\s+by|having)\b", sql, re.IGNORECASE))

def _extract_tables_from_sql(sql: str) -> Set[str]:
    """Heuristic ekstraksi nama tabel dari SQL (tanpa sqlglot)."""
    tables: Set[str] = set()
    # FROM tbl / JOIN tbl
    for pat in (r"\bfrom\s+(\w+)", r"\bjoin\s+(\w+)"):
        for m in re.finditer(pat, sql, re.IGNORECASE):
            tables.add(m.group(1).lower())
    return tables

def _extract_columns_from_sql(sql: str) -> Set[str]:
    """Heuristic: ekstraksi kolom qualified (table.col) dari Gold SQL."""
    cols: Set[str] = set()
    for m in re.finditer(r"\b(\w+)\.(\w+)\b", sql):
        table = m.group(1).lower()
        col = m.group(2).lower()
        cols.add(f"{table}.{col}")
    return cols


# =============================================================================
# PostgreSQL Execution
# =============================================================================

_pg_conn = None

def _get_pg_conn():
    """Lazily open a PostgreSQL connection (reused across queries)."""
    global _pg_conn
    if _pg_conn is not None:
        try:
            # Ping — if broken, reset
            _pg_conn.cursor().execute("SELECT 1")
            return _pg_conn
        except Exception:
            _pg_conn = None

    try:
        import psycopg2
        conn = psycopg2.connect(
            host=PG_HOST,
            port=PG_PORT,
            user=PG_USER,
            password=PG_PASSWORD,
            dbname=PG_DATABASE,
        )
        conn.autocommit = True
        if PG_SCHEMA:
            try:
                conn.cursor().execute(f"SET search_path = {PG_SCHEMA}, public;")
            except Exception:
                pass
        _pg_conn = conn
        return _pg_conn
    except Exception as exc:
        print(f"[DB] Cannot connect to PostgreSQL: {exc}")
        return None


def _execute_sql_pg(sql: str) -> Tuple[Optional[List[Tuple]], Optional[str]]:
    """
    Execute SQL on PostgreSQL.
    Returns (rows_as_tuples, error_message).
    rows_as_tuples is None on error.
    """
    conn = _get_pg_conn()
    if conn is None:
        return None, "PostgreSQL connection unavailable"

    try:
        import psycopg2
        clean = sql.strip()
        if clean.endswith(";"):
            clean = clean[:-1]
        clean = clean.replace("`", "")

        cursor = conn.cursor()
        cursor.execute(clean)
        if cursor.description:
            rows = cursor.fetchall()
            return rows, None
        else:
            return [], None
    except Exception as exc:
        # Reset connection on error
        global _pg_conn
        try:
            _pg_conn.close()
        except Exception:
            pass
        _pg_conn = None
        return None, str(exc)


def _rows_to_frozen_set(rows: Optional[List[Tuple]]) -> Optional[frozenset]:
    """Convert result rows to a frozenset for set-based comparison."""
    if rows is None:
        return None
    try:
        return frozenset(
            frozenset(
                (str(v).strip().lower() if v is not None else "null")
                for v in row
            )
            for row in rows
        )
    except Exception:
        return None


def compute_execution_accuracy(
    gold_sql: str,
    pred_sql: str,
) -> Tuple[Optional[bool], Optional[bool], Optional[bool]]:
    """
    Returns (gold_exec_ok, pred_exec_ok, execution_match).
    All None if DB unavailable.
    """
    gold_rows, gold_err = _execute_sql_pg(gold_sql)
    gold_ok = gold_err is None

    pred_rows, pred_err = _execute_sql_pg(pred_sql)
    pred_ok = pred_err is None

    if not gold_ok or not pred_ok:
        match = False if (gold_ok and not pred_ok) else None
        if gold_ok and pred_ok:
            match = None  # Both failed: undefined
        return gold_ok, pred_ok, match

    gold_set = _rows_to_frozen_set(gold_rows)
    pred_set = _rows_to_frozen_set(pred_rows)

    if gold_set is None or pred_set is None:
        return gold_ok, pred_ok, None

    return gold_ok, pred_ok, (gold_set == pred_set)


# =============================================================================
# Inference Module Loader
# =============================================================================

def _load_inference_module(script_path: Path):
    module_name = "query_understanding_infer_q1"
    if module_name in sys.modules:
        return sys.modules[module_name]
    if not script_path.exists():
        raise FileNotFoundError(f"Inference script not found: {script_path}")
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import module from: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# Monkey-Patch Timing Wrappers
# =============================================================================

class _StageTimer:
    """Thread-local (single-threaded here) container for per-stage timings."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.splade_latency_s:    float = 0.0
        self.reasoning_latency_s: float = 0.0
        self.sql_gen_initial_latency_s: float = 0.0
        self.sql_gen_correction_latency_s: float = 0.0
        self.sql_gen_latency_s:   float = 0.0
        # Extra info captured during monkey-patched calls
        self.reasoning_retry_count:      int  = 0
        self.heuristic_override_triggered: bool = False
        self.sql_initial_schema_valid:   bool = False
        self.self_correction_triggered:  bool = False
        self.schema_violations_captured: List[str] = []


_timer = _StageTimer()


def _patch_module(mod) -> None:
    """
    Monkey-patch the inference module to capture per-stage timing and
    additional quality signals without modifying the source file.
    """
    # ── SPLADE ──────────────────────────────────────────────────────────────
    _orig_splade = mod.get_splade_candidates

    def _timed_splade(*args, **kwargs):
        t0 = time.perf_counter()
        result = _orig_splade(*args, **kwargs)
        _timer.splade_latency_s = time.perf_counter() - t0
        return result

    mod.get_splade_candidates = _timed_splade

    # ── Reasoning Trace ──────────────────────────────────────────────────────
    _orig_reasoning = mod._build_reasoning_trace

    def _timed_reasoning(*args, **kwargs):
        t0 = time.perf_counter()
        result = _orig_reasoning(*args, **kwargs)
        _timer.reasoning_latency_s = time.perf_counter() - t0
        return result

    mod._build_reasoning_trace = _timed_reasoning

    # (SQL Gen latency calculation is now derived from stream accumulation below)

    # ── LLM Stream (Initial vs Correction SQL Gen) ───────────────────────────
    _orig_stream = getattr(mod, "_stream_llm_text", None)
    if _orig_stream:
        def _timed_stream(*args, **kwargs):
            t0 = time.perf_counter()
            result = _orig_stream(*args, **kwargs)
            duration = time.perf_counter() - t0

            prompt = args[0] if len(args) > 0 else kwargs.get("prompt", "")
            # Heuristic to detect if this is SQL generation prompt
            if "Return one complete SQL statement ending with ';'" in prompt:
                if _timer.sql_gen_initial_latency_s == 0.0:
                    _timer.sql_gen_initial_latency_s = duration
                else:
                    _timer.sql_gen_correction_latency_s += duration
            return result
        mod._stream_llm_text = _timed_stream

    # ── Heuristic Override Detection ─────────────────────────────────────────
    # We wrap _normalize_reasoning_trace to detect if heuristic override fired.
    _orig_normalize = mod._normalize_reasoning_trace

    def _patched_normalize(trace, *, candidates, candidate_tables, limit, query=""):
        result = _orig_normalize(
            trace,
            candidates=candidates,
            candidate_tables=candidate_tables,
            limit=limit,
            query=query,
        )
        # Heuristic override: LLM returned nested_pattern=none or nested_needed=False,
        # but after normalization nested_needed=True with a non-none pattern.
        llm_nested = bool(trace.get("nested_needed"))
        llm_pattern = str(trace.get("nested_pattern") or "none").strip()
        final_nested = bool(result.get("nested_needed"))
        final_pattern = str(result.get("nested_pattern") or "none").strip()

        if final_nested and not llm_nested and llm_pattern in ("none", ""):
            _timer.heuristic_override_triggered = True
        elif final_nested and final_pattern != "none" and llm_pattern in ("none", ""):
            _timer.heuristic_override_triggered = True
        return result

    mod._normalize_reasoning_trace = _patched_normalize

    # ── Schema Validation Self-Correction ────────────────────────────────────
    # Wrap validate_sql_schema_against_db_sql to capture first-pass validity.
    _orig_validate = mod.validate_sql_schema_against_db_sql
    _first_validate_done = [False]

    def _patched_validate(sql):
        is_valid, violations = _orig_validate(sql)
        if not _first_validate_done[0]:
            _first_validate_done[0] = True
            _timer.sql_initial_schema_valid = is_valid
            _timer.schema_violations_captured = list(violations or [])
            if not is_valid:
                _timer.self_correction_triggered = True
        return is_valid, violations

    mod.validate_sql_schema_against_db_sql = _patched_validate

    # Keep reference to reset the first_validate flag between queries
    mod.__q1_first_validate_done__ = _first_validate_done


def _reset_for_query(mod) -> None:
    """Reset all timer state before each query run."""
    _timer.reset()
    if hasattr(mod, "__q1_first_validate_done__"):
        mod.__q1_first_validate_done__[0] = False


# =============================================================================
# Reasoning Retry Count Capture
# =============================================================================

def _count_reasoning_retries(reasoning_trace_raw: str) -> int:
    """
    Estimate reasoning retry count from the raw trace.
    The `_build_reasoning_trace` retries up to 3 times.
    Since we can't easily instrument the loop without source changes,
    we detect this heuristically: if reasoning_trace is None (returned None),
    it implies all 3 attempts failed → count=3. Otherwise 0 (success on first try).
    For intermediate retries, we can't distinguish without deeper patching.
    Returns 0 (success first try) or 3 (all failed/fallback).
    """
    # If the raw trace is non-empty JSON → at least one attempt succeeded
    if reasoning_trace_raw and reasoning_trace_raw.strip().startswith("{"):
        return 0
    # Fallback triggered = all attempts failed
    return 3


# =============================================================================
# Retrieval Quality Metrics
# =============================================================================

def compute_table_recall(gold_sql: str, allowed_tables: List[str]) -> bool:
    """True if ALL tables used in gold_sql are present in allowed_tables."""
    gold_tables = _extract_tables_from_sql(gold_sql)
    if not gold_tables:
        return True  # vacuously true
    allowed_set = {t.lower() for t in (allowed_tables or [])}
    return gold_tables.issubset(allowed_set)


def compute_column_recall(gold_sql: str, splade_candidates_raw: List[str]) -> float:
    """
    Fraction of qualified columns (table.col) in gold_sql that appear in
    SPLADE candidates (before key-column augmentation).
    """
    gold_cols = _extract_columns_from_sql(gold_sql)
    if not gold_cols:
        return 1.0  # vacuously 1.0
    splade_set = {c.lower() for c in (splade_candidates_raw or [])}
    hits = sum(1 for c in gold_cols if c in splade_set)
    return round(hits / len(gold_cols), 4)


# =============================================================================
# Core: run one (item, mode) pair
# =============================================================================

def run_single(
    mod,
    item: GroundTruthItem,
    mode: str,
    *,
    top_k: int = 20,
    top_k_tables: int = 5,
    limit: int = 10,
    reasoning_max_tokens: int = 512,
    sql_max_tokens: int = 512,
    ctx: int = 8192,
    enable_exec: bool = True,
) -> EvalRecord:
    """Run inference for one test item in one mode and collect all Q1 metrics."""

    flags = MODE_FLAGS[mode]
    disable_splade = flags["disable_splade"]
    disable_decomp = flags["disable_decomp"]

    rec = EvalRecord(
        test_id=item.test_id,
        mode=mode,
        difficulty_type=item.difficulty_type,
        nl_query=item.question,
        gold_sql=item.gold_sql,
    )

    # ── Gold SQL analysis ────────────────────────────────────────────────────
    rec.join_needed_gold     = _sql_has_join(item.gold_sql)
    rec.nested_needed_gold   = _sql_has_subquery(item.gold_sql)
    rec.has_aggregation_gold = _sql_has_aggregation(item.gold_sql)

    # ── Reset monkey-patch state ─────────────────────────────────────────────
    _reset_for_query(mod)

    # ── Run inference ────────────────────────────────────────────────────────
    mod.__dict__["_llm_ctx"] = ctx
    t_total_start = time.perf_counter()

    try:
        result = mod.ask(
            item.question,
            top_k=top_k,
            top_k_tables=top_k_tables,
            limit=limit,
            reasoning_max_tokens=reasoning_max_tokens,
            sql_max_tokens=sql_max_tokens,
            include_desc=True,
            use_vector_store=True,
            disable_splade=disable_splade,
            disable_decomp=disable_decomp,
            emit_step_trace=False,
            step_printer=None,
        )
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        rec.error = f"{type(exc).__name__}: {exc}"
        rec.total_latency_s = time.perf_counter() - t_total_start
        return rec

    rec.total_latency_s = time.perf_counter() - t_total_start

    # ── Stage latencies ──────────────────────────────────────────────────────
    rec.splade_latency_s    = round(_timer.splade_latency_s,    4)
    rec.reasoning_latency_s = round(_timer.reasoning_latency_s, 4)
    rec.sql_gen_initial_latency_s = round(_timer.sql_gen_initial_latency_s, 4)
    rec.sql_gen_correction_latency_s = round(_timer.sql_gen_correction_latency_s, 4)
    rec.sql_gen_latency_s   = round(rec.sql_gen_initial_latency_s + rec.sql_gen_correction_latency_s, 4)
    rec.total_latency_s     = round(rec.total_latency_s,        4)

    # ── SPLADE retrieval quality ─────────────────────────────────────────────
    splade_raw     = result.get("splade_candidates_raw", [])
    allowed_tables = result.get("allowed_tables", [])
    rec.splade_candidate_count = len(splade_raw)
    rec.table_recall_hit       = compute_table_recall(item.gold_sql, allowed_tables)
    rec.col_recall_at_k        = compute_column_recall(item.gold_sql, splade_raw)

    # ── CoT reasoning flags ──────────────────────────────────────────────────
    trace = result.get("reasoning_trace") or {}
    rec.join_needed_pred          = bool(trace.get("join_needed", False))
    rec.nested_needed_pred        = bool(trace.get("nested_needed", False))
    rec.nested_pattern_pred       = str(trace.get("nested_pattern") or "none")
    rec.advanced_aggregation_pred = bool(trace.get("advanced_aggregation_needed", False))
    rec.heuristic_override_triggered = _timer.heuristic_override_triggered

    # Reasoning retry count heuristic
    reasoning_raw = result.get("reasoning_trace_raw", "")
    rec.reasoning_retry_count = _count_reasoning_retries(reasoning_raw)
    # If fallback was used (reasoning_trace is default dict with query as intent)
    if not result.get("reasoning_trace") or not trace.get("intent", "").strip():
        rec.reasoning_retry_count = 3  # all attempts exhausted

    # ── SQL self-correction ──────────────────────────────────────────────────
    rec.sql_initial_schema_valid  = _timer.sql_initial_schema_valid
    rec.self_correction_triggered = _timer.self_correction_triggered
    violations = _timer.schema_violations_captured or result.get("schema_violations") or []
    rec.schema_violation_count    = len(violations)
    # Extract unique violation types (first keyword of each violation message)
    viol_types = set()
    for v in violations:
        if v.lower().startswith("unknown qualified"):
            viol_types.add("unknown_qualified_column")
        elif v.lower().startswith("unknown unqualified"):
            viol_types.add("unknown_unqualified_column")
        elif v.lower().startswith("unknown tables"):
            viol_types.add("unknown_table")
        elif "parse error" in v.lower():
            viol_types.add("sql_parse_error")
        elif "placeholder" in v.lower():
            viol_types.add("parameterized_sql")
        elif "unbalanced" in v.lower():
            viol_types.add("unbalanced_parentheses")
        elif v.lower().startswith("empty"):
            viol_types.add("empty_sql")
        else:
            viol_types.add("other")
    rec.schema_violation_types = "|".join(sorted(viol_types)) if viol_types else ""

    # ── Predicted SQL ────────────────────────────────────────────────────────
    rec.pred_sql = _clean_sql(result.get("sql", ""))

    # ── Execution Accuracy ───────────────────────────────────────────────────
    if enable_exec and rec.pred_sql and item.gold_sql:
        gold_ok, pred_ok, match = compute_execution_accuracy(item.gold_sql, rec.pred_sql)
        rec.gold_sql_exec_ok = gold_ok
        rec.pred_sql_exec_ok = pred_ok
        rec.execution_match  = match

    return rec


# =============================================================================
# Output Helpers
# =============================================================================

CSV_COLUMNS = [
    "test_id", "mode", "difficulty_type", "nl_query", "gold_sql", "pred_sql",
    "splade_latency_s", "reasoning_latency_s", "sql_gen_initial_latency_s", 
    "sql_gen_correction_latency_s", "sql_gen_latency_s", "total_latency_s",
    "splade_candidate_count", "table_recall_hit", "col_recall_at_k",
    "join_needed_gold", "nested_needed_gold", "has_aggregation_gold",
    "join_needed_pred", "nested_needed_pred", "nested_pattern_pred",
    "advanced_aggregation_pred", "heuristic_override_triggered",
    "reasoning_retry_count",
    "sql_initial_schema_valid", "self_correction_triggered",
    "schema_violation_count", "schema_violation_types",
    "pred_sql_exec_ok", "gold_sql_exec_ok", "execution_match",
    "error",
]


def record_to_row(rec: EvalRecord) -> Dict[str, Any]:
    d = asdict(rec)
    # Convert booleans/None to Excel-friendly values
    for k, v in d.items():
        if v is True:
            d[k] = 1
        elif v is False:
            d[k] = 0
        elif v is None:
            d[k] = ""
    return d


def write_jsonl_record(f, rec: EvalRecord) -> None:
    d = asdict(rec)
    f.write(json.dumps(d, ensure_ascii=False) + "\n")
    f.flush()


def write_csv_header(csv_writer) -> None:
    csv_writer.writerow(CSV_COLUMNS)


def write_csv_record(csv_writer, rec: EvalRecord) -> None:
    row = record_to_row(rec)
    csv_writer.writerow([row.get(c, "") for c in CSV_COLUMNS])


def compute_summary(records: List[EvalRecord]) -> Dict[str, Any]:
    """Compute aggregate metrics for a list of records (one or more modes)."""
    by_mode: Dict[str, List[EvalRecord]] = {}
    for r in records:
        by_mode.setdefault(r.mode, []).append(r)

    summary: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_records": len(records),
        "by_mode": {},
    }

    for mode, recs in by_mode.items():
        n = len(recs)
        n_ex = sum(1 for r in recs if r.execution_match is not None)
        ex_hits = sum(1 for r in recs if r.execution_match is True)

        by_diff: Dict[str, Dict[str, Any]] = {}
        for r in recs:
            d = by_diff.setdefault(r.difficulty_type, {"n": 0, "ex_hits": 0, "ex_n": 0})
            d["n"] += 1
            if r.execution_match is not None:
                d["ex_n"] += 1
                if r.execution_match is True:
                    d["ex_hits"] += 1

        for d_stats in by_diff.values():
            d_stats["ex_rate"] = round(d_stats["ex_hits"] / d_stats["ex_n"], 4) if d_stats["ex_n"] else None

        latencies = [r.total_latency_s for r in recs if r.total_latency_s > 0]
        schema_ok = [r for r in recs if r.sql_initial_schema_valid]

        summary["by_mode"][mode] = {
            "n_tests": n,
            # EX (Execution Accuracy)
            "ex_rate_overall": round(ex_hits / n_ex, 4) if n_ex else None,
            "ex_hits": ex_hits,
            "ex_n_evaluated": n_ex,
            # Latency
            "avg_total_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else None,
            "avg_splade_latency_s": round(sum(r.splade_latency_s for r in recs) / n, 4),
            "avg_reasoning_latency_s": round(sum(r.reasoning_latency_s for r in recs) / n, 4),
            "avg_sql_gen_initial_latency_s": round(sum(r.sql_gen_initial_latency_s for r in recs) / n, 4),
            "avg_sql_gen_correction_latency_s": round(sum(r.sql_gen_correction_latency_s for r in recs) / n, 4),
            "avg_sql_gen_latency_s": round(sum(r.sql_gen_latency_s for r in recs) / n, 4),
            # Schema validity
            "schema_initial_valid_rate": round(len(schema_ok) / n, 4) if n else None,
            "self_correction_rate": round(sum(1 for r in recs if r.self_correction_triggered) / n, 4),
            # Retrieval quality
            "avg_table_recall_hit": round(sum(1 for r in recs if r.table_recall_hit) / n, 4),
            "avg_col_recall_at_k": round(sum(r.col_recall_at_k for r in recs) / n, 4),
            # Heuristic override
            "heuristic_override_rate": round(sum(1 for r in recs if r.heuristic_override_triggered) / n, 4),
            # Per difficulty
            "by_difficulty": by_diff,
        }

    return summary


# =============================================================================
# Read existing JSONL to support resume
# =============================================================================

def read_done_keys(jsonl_path: Path) -> Set[Tuple[int, str]]:
    """Return set of (test_id, mode) tuples already in the output JSONL."""
    if not jsonl_path.exists():
        return set()
    done: Set[Tuple[int, str]] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and "test_id" in obj and "mode" in obj:
                done.add((int(obj["test_id"]), str(obj["mode"])))
        except Exception:
            pass
    return done


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Q1 Journal Evaluator — collect comprehensive per-pipeline metrics"
    )
    parser.add_argument("--growntruth", type=str, default=str(GROUNDTRUTH_PATH))
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        help="Run only this mode (cot_splade / only_cot / only_splade / baseline). "
             "Default: semua 4 mode.",
    )
    parser.add_argument(
        "--test",
        type=int,
        default=0,
        help="Jalankan satu test_id saja (0 = semua).",
    )
    parser.add_argument("--top_k",              type=int, default=20)
    parser.add_argument("--top_k_tables",       type=int, default=5)
    parser.add_argument("--limit",              type=int, default=10)
    parser.add_argument("--reasoning_max_tokens", type=int, default=512)
    parser.add_argument("--sql_max_tokens",     type=int, default=512)
    parser.add_argument("--ctx",               type=int, default=8192)
    parser.add_argument(
        "--no-exec",
        action="store_true",
        help="Skip PostgreSQL execution (EX = null). Useful when DB tidak tersedia.",
    )
    parser.add_argument(
        "--no-resume",
        dest="no_resume",
        action="store_true",
        help="Nonaktifkan auto-resume: jalankan ulang semua test, termasuk yang sudah ada di output. "
             "Default: program SELALU auto-resume jika output JSONL ditemukan.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Hapus semua output files lalu mulai dari awal (implies --no-resume).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Direktori output (default: q1_results/).",
    )
    parser.add_argument(
        "--easy",   action="store_true", help="Only Easy tests"
    )
    parser.add_argument(
        "--medium", action="store_true", help="Only Medium tests"
    )
    parser.add_argument(
        "--hard",   action="store_true", help="Only Hard tests"
    )
    parser.add_argument(
        "--extra",  action="store_true", help="Only Extra (Nested Query) tests"
    )
    args = parser.parse_args()

    modes_to_run = ALL_MODES if args.mode is None else [args.mode]
    if args.mode is not None and args.mode not in MODE_FLAGS:
        print(f"[ERROR] Unknown mode: {args.mode}. Choose from: {ALL_MODES}")
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load ground truth
    items = parse_groundtruth(Path(args.growntruth))

    # Filter by difficulty
    selected_levels = []
    if args.easy:   selected_levels.append("Easy")
    if args.medium: selected_levels.append("Medium")
    if args.hard:   selected_levels.append("Hard")
    if args.extra:  selected_levels.append("Extra (Nested Query)")
    if selected_levels:
        items = [i for i in items if i.difficulty_type in selected_levels]

    # Filter by single test
    if args.test:
        items = [i for i in items if i.test_id == args.test]
        if not items:
            print(f"[ERROR] TEST {args.test:02d} not found in ground truth.")
            return 1

    print(f"[Q1 Evaluator] Ground truth: {len(items)} tests")
    print(f"[Q1 Evaluator] Modes: {modes_to_run}")
    print(f"[Q1 Evaluator] Output dir: {out_dir}")
    print()

    # Load inference module (once — shared across all modes)
    os.chdir(PROJECT_ROOT)
    try:
        mod = _load_inference_module(INFERENCE_SCRIPT)
    except Exception as exc:
        print(f"[ERROR] Failed to load inference module: {exc}")
        traceback.print_exc()
        return 1

    # Apply monkey-patches
    _patch_module(mod)

    # Test PostgreSQL connectivity
    enable_exec = not args.no_exec
    if enable_exec:
        conn_test = _get_pg_conn()
        if conn_test is None:
            print("[DB] PostgreSQL not reachable → EX will be recorded as null.")
            print("[DB]   Use --no-exec to suppress this message.")
            enable_exec = False
        else:
            print(f"[DB] PostgreSQL connected: {PG_DATABASE}@{PG_HOST}")
    else:
        print("[DB] Execution Accuracy disabled (--no-exec).")
    print()

    # Collect all records (in-memory, for summary computation at end)
    all_records: List[EvalRecord] = []

    total_runs = len(items) * len(modes_to_run)
    run_idx = 0

    jsonl_file = None
    csv_file = None

    try:
        for mode in modes_to_run:
            mode_dir = out_dir / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            
            mode_jsonl_path = mode_dir / f"test_growntruth_type_{mode}.jsonl"
            mode_csv_path   = mode_dir / f"q1_eval_{mode}_{timestamp}.csv"
            
            # --fresh: hapus output lama lalu mulai dari nol
            if args.fresh:
                for p in [mode_jsonl_path, mode_csv_path]:
                    if p.exists():
                        p.unlink()
                        print(f"[FRESH]  Dihapus: {p.name}")

            # Auto-resume (default ON, dimatikan dengan --no-resume atau --fresh)
            do_resume = not args.no_resume and not args.fresh
            done_keys: Set[Tuple[int, str]] = set()
            if do_resume:
                done_keys = read_done_keys(mode_jsonl_path)
                if done_keys:
                    remaining = sum(1 for it in items if (it.test_id, mode) not in done_keys)
                    print(f"[AUTO-RESUME] Mode '{mode}': "
                          f"{len(done_keys)} sudah selesai, {remaining} tersisa.")
                    # Jika mode ini sudah 100% selesai, skip seluruh mode
                    if remaining == 0:
                        print(f"[AUTO-RESUME] Mode '{mode}' sudah lengkap — dilewati.")
                        # Baca records yang sudah ada untuk summary
                        for line in mode_jsonl_path.read_text(encoding="utf-8").splitlines():
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                obj = json.loads(line)
                                # Rebuild minimal EvalRecord for summary
                                r = EvalRecord(**{k: obj.get(k, v)
                                                  for k, v in EvalRecord().__dict__.items()
                                                  if k in obj})
                                all_records.append(r)
                            except Exception:
                                pass
                        continue  # skip ke mode berikutnya
                else:
                    if mode_jsonl_path.exists():
                        print(f"[AUTO-RESUME] Mode '{mode}': output JSONL ada tapi kosong — mulai dari awal.")
                    else:
                        print(f"[AUTO-RESUME] Mode '{mode}': belum ada output — mulai dari awal.")

            # Open output files
            jsonl_file = mode_jsonl_path.open("a", encoding="utf-8")
            csv_file   = mode_csv_path.open("a", newline="", encoding="utf-8-sig")
            csv_writer = csv.writer(csv_file)

            # Write CSV header only if new file
            if mode_csv_path.stat().st_size == 0:
                write_csv_header(csv_writer)

            print(f"\n{'='*60}")
            print(f"  MODE: {mode.upper()}")
            print(f"  disable_splade={MODE_FLAGS[mode]['disable_splade']}, "
                  f"disable_decomp={MODE_FLAGS[mode]['disable_decomp']}")
            print(f"{'='*60}")

            for item in items:
                run_idx += 1
                key = (item.test_id, mode)

                if key in done_keys:
                    print(f"  [SKIP] TEST {item.test_id:02d} / {mode} (already done)")
                    continue

                print(f"  [{run_idx}/{total_runs}] TEST {item.test_id:02d} "
                      f"({item.difficulty_type}) | mode={mode}")
                print(f"         Q: {item.question[:80]}")

                rec = run_single(
                    mod,
                    item,
                    mode,
                    top_k=args.top_k,
                    top_k_tables=args.top_k_tables,
                    limit=args.limit,
                    reasoning_max_tokens=args.reasoning_max_tokens,
                    sql_max_tokens=args.sql_max_tokens,
                    ctx=args.ctx,
                    enable_exec=enable_exec,
                )

                # Print quick metrics
                ex_str = "?" if rec.execution_match is None else ("✓" if rec.execution_match else "✗")
                print(f"         SQL: {rec.pred_sql[:80]}")
                print(f"         EX={ex_str}  "
                      f"schema_ok={rec.sql_initial_schema_valid}  "
                      f"correction={rec.self_correction_triggered}  "
                      f"t_total={rec.total_latency_s:.2f}s  "
                      f"heuristic_override={rec.heuristic_override_triggered}")
                if rec.error:
                    print(f"         ERROR: {rec.error}")

                # Write outputs
                write_jsonl_record(jsonl_file, rec)
                write_csv_record(csv_writer, rec)
                all_records.append(rec)

            jsonl_file.close()
            csv_file.close()
            jsonl_file = None
            csv_file = None

    except KeyboardInterrupt:
        print("\n[Interrupted] Saving partial results...")
    finally:
        if jsonl_file: jsonl_file.close()
        if csv_file: csv_file.close()

    # Compute and save summary
    summary_path = out_dir / f"q1_summary_all_{timestamp}.json"
    if all_records:
        summary = compute_summary(all_records)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n{'='*60}")
        print(f"  SUMMARY")
        print(f"{'='*60}")
        for mode, stats in summary["by_mode"].items():
            ex_rate = stats.get("ex_rate_overall")
            ex_str  = f"{ex_rate*100:.1f}%" if ex_rate is not None else "N/A"
            schema_rate = stats.get("schema_initial_valid_rate")
            schema_str  = f"{schema_rate*100:.1f}%" if schema_rate is not None else "N/A"
            correction_rate = stats.get("self_correction_rate", 0)
            print(f"\n  [{mode.upper()}]")
            print(f"    EX Rate              : {ex_str}  ({stats['ex_hits']}/{stats['ex_n_evaluated']} evaluated)")
            print(f"    Schema Valid (1st)   : {schema_str}")
            print(f"    Self-Correction Rate : {correction_rate*100:.1f}%")
            print(f"    Heuristic Override   : {stats.get('heuristic_override_rate',0)*100:.1f}%")
            print(f"    Table Recall Hit     : {stats.get('avg_table_recall_hit',0)*100:.1f}%")
            print(f"    Col Recall@K         : {stats.get('avg_col_recall_at_k',0)*100:.1f}%")
            print(f"    Avg Latency (total)  : {stats.get('avg_total_latency_s') or 'N/A'}s")
    else:
        print("\n[Q1 Evaluator] No records collected.")

    print(f"\n[Q1 Evaluator] DONE")
    if all_records:
        print(f"  Results saved in : {out_dir}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
