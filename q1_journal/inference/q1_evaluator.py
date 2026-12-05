# -*- coding: utf-8 -*-
"""
q1_evaluator.py
---------------
Evaluator untuk kebutuhan data publikasi Jurnal Q1.

Mengumpulkan data lengkap per-pipeline per-query:
  1. Per-stage latency  (SPLADE / Reasoning / SQL Gen / Total)
  2. SPLADE Retrieval Quality  (Table Recall, Column Recall@K)
  3. Query Decomp Reasoning Quality  (heuristic override, retry count, flags)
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
  python q1_evaluator.py --mode qd_splade        # satu mode saja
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
GROUNDTRUTH_PATH = PROJECT_ROOT / "test-growntruth" / "growntruth" / "growntruth_type_backup_100.txt"
INFERENCE_SCRIPT = PROJECT_ROOT / "resoning_and_inference" / "01-query_under_standing - query decomp.py"
RESULTS_DIR = Path(__file__).resolve().parent / "q1_results"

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
ALL_MODES = ["qd_splade", "only_qd", "only_splade", "baseline"]

MODE_FLAGS: Dict[str, Dict[str, Any]] = {
    "qd_splade":      {"disable_splade": False, "decomp_mode": "llm"},
    "only_qd":        {"disable_splade": True,  "decomp_mode": "llm"},
    "only_splade":    {"disable_splade": False, "decomp_mode": "none"},
    "baseline":       {"disable_splade": True,  "decomp_mode": "none"},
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
    splade_recall:        Optional[float] = None     # fraksi gold columns di splade_candidates_raw

    # Gold SQL characteristics




    # Query Decomp reasoning predictions
    decomp_parse_ok: Optional[bool] = None
    prompt_tokens: int = 0
    raw_sql: str = ""
    n_steps: int = 0
    steps: str = ""
    sql_prompt: str = ""








    # SQL generation & self-correction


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


def compute_column_recall(gold_sql: str, candidates: Sequence[str]) -> float:
    gold_cols = _extract_columns_from_sql(gold_sql)
    if not gold_cols:
        return 1.0
    cand_lower = {c.lower() for c in candidates}
    matched = sum(1 for gc in gold_cols if gc in cand_lower)
    return matched / len(gold_cols)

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

    has_order_by = "order by" in gold_sql.lower()
    
    if has_order_by:
        def stringify_rows(rows):
            return [tuple(str(v).strip().lower() if v is not None else "null" for v in row) for row in rows]
        gold_list = stringify_rows(gold_rows)
        pred_list = stringify_rows(pred_rows)
        return gold_ok, pred_ok, (gold_list == pred_list)
    else:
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
    """Container for per-stage timings."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.splade_latency_s:    float = 0.0
        self.reasoning_latency_s: float = 0.0
        self.sql_gen_latency_s:   float = 0.0


_timer = _StageTimer()


def _patch_module(mod) -> None:
    pass



def run_single(
    mod,
    item: GroundTruthItem,
    mode: str,
    *,
    top_k: int = 10,
    top_k_tables: int = 5,
    limit: int = 10,
    reasoning_max_tokens: int = 2048,
    sql_max_tokens: int = 2048,
    ctx: int = 16384,
    enable_exec: bool = True,
) -> EvalRecord:
    """Run inference for one test item in one mode and collect all Q1 metrics."""

    flags = MODE_FLAGS[mode]
    disable_splade = flags["disable_splade"]
    decomp_mode = flags["decomp_mode"]

    rec = EvalRecord(
        test_id=item.test_id,
        mode=mode,
        difficulty_type=item.difficulty_type,
        nl_query=item.question,
        gold_sql=item.gold_sql,
    )

    # ── Gold SQL analysis ────────────────────────────────────────────────────

    # ── Reset monkey-patch state ─────────────────────────────────────────────


    # ── Run inference ────────────────────────────────────────────────────────
    mod.__dict__["_llm_ctx"] = ctx
    t_total_start = time.perf_counter()

    try:
        result = mod.ask(
            item.question,
            top_k=top_k,
            top_k_tables=top_k_tables,
            reasoning_max_tokens=reasoning_max_tokens,
            sql_max_tokens=sql_max_tokens,
            use_vector_store=True,
            disable_splade=disable_splade,
            decomp_mode=decomp_mode,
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
    lat = result.get("latensi", {})
    rec.splade_latency_s    = round(lat.get("splade", 0.0), 4)
    rec.reasoning_latency_s = round(lat.get("reasoning", 0.0), 4)
    rec.sql_gen_latency_s   = round(lat.get("sql", 0.0), 4)
    rec.total_latency_s     = round(rec.total_latency_s,        4)

    # ── SPLADE retrieval quality ─────────────────────────────────────────────
    splade_raw     = result.get("splade_candidates_raw", [])
    allowed_tables = result.get("allowed_tables", [])
    rec.splade_candidate_count = len(splade_raw)
    rec.splade_recall = compute_column_recall(item.gold_sql, result.get("columns_for_sql", [])) if not flags["disable_splade"] else None

    # ── Query Decomp reasoning flags ──────────────────────────────────────────────────
    trace = result.get("reasoning_trace") or {}
    rec.decomp_parse_ok = result.get("decomp_parse_ok")
    rec.raw_sql = result.get("raw_sql", "")
    rec.prompt_tokens = result.get('prompt_tokens', 0)
    rec.n_steps = result.get('n_steps', 0)
    rec.steps = str(result.get('steps', []))
    rec.sql_prompt = result.get('sql_prompt', '')
    violations = result.get("schema_violations") or []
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
        elif v.lower().startswith("postgresql error"):
            viol_types.add("postgresql_execution_error")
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
    "splade_candidate_count", "splade_recall",

    
    "decomp_parse_ok", "n_steps", "steps", "prompt_tokens", "raw_sql", "sql_prompt", 
    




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
            d = by_diff.setdefault(r.difficulty_type, {
                "n": 0, "ex_hits": 0, "ex_n": 0,
                "lat_splade": [], "lat_reasoning": [], "lat_sql_gen": [], "lat_total": [],
                "pg_errors": 0, "schema_errors": 0,
            })
            d["n"] += 1
            if r.execution_match is not None:
                d["ex_n"] += 1
                if r.execution_match is True:
                    d["ex_hits"] += 1
            
            d["lat_splade"].append(r.splade_latency_s)
            d["lat_reasoning"].append(r.reasoning_latency_s)
            d["lat_sql_gen"].append(r.sql_gen_latency_s)
            if r.total_latency_s > 0:
                d["lat_total"].append(r.total_latency_s)
            
            if "postgresql_execution_error" in r.schema_violation_types:
                d["pg_errors"] += 1
            if r.schema_violation_count > 0 and "postgresql_execution_error" not in r.schema_violation_types:
                d["schema_errors"] += 1

        for d_stats in by_diff.values():
            n_d = d_stats["n"]
            d_stats["ex_rate"] = round(d_stats["ex_hits"] / d_stats["ex_n"], 4) if d_stats["ex_n"] else None
            
            def _avg(lst):
                return round(sum(lst)/len(lst), 4) if lst else None
            
            d_stats["latency"] = {
                "splade": _avg(d_stats["lat_splade"]),
                "reasoning": _avg(d_stats["lat_reasoning"]),
                "sql_gen": _avg(d_stats["lat_sql_gen"]),
                "total_pipeline": _avg(d_stats["lat_total"]),
            }
            # Clean up raw lists
            for k in ["lat_splade", "lat_reasoning", "lat_sql_gen", "lat_total"]:
                del d_stats[k]
                
            d_stats["pg_error_rate"] = round(d_stats["pg_errors"] / n_d, 4) if n_d else 0.0
            d_stats["schema_error_rate"] = round(d_stats["schema_errors"] / n_d, 4) if n_d else 0.0

        latencies = [r.total_latency_s for r in recs if r.total_latency_s > 0]
        parse_recs = [r for r in recs if r.decomp_parse_ok is not None]
        parse_rate = round(sum(1 for r in parse_recs if r.decomp_parse_ok) / len(parse_recs), 4) if parse_recs else None

        splade_recalls = [r.splade_recall for r in recs if r.splade_recall is not None]
        avg_splade_recall = round(sum(splade_recalls) / len(splade_recalls), 4) if splade_recalls else None

        summary["by_mode"][mode] = {
            "n_tests": n,
            # EX (Execution Accuracy)
            "ex_rate_overall": round(ex_hits / n_ex, 4) if n_ex else None,
            "ex_hits": ex_hits,
            "ex_n_evaluated": n_ex,
            # Query Decomp Parse Rate
            "decomp_parse_rate": parse_rate,
            # Latency
            "avg_total_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else None,
            "avg_splade_latency_s": round(sum(r.splade_latency_s for r in recs) / n, 4),
            "avg_reasoning_latency_s": round(sum(r.reasoning_latency_s for r in recs) / n, 4),
            "avg_sql_gen_latency_s": round(sum(r.sql_gen_latency_s for r in recs) / n, 4),
            # Retrieval quality
            "avg_splade_recall": avg_splade_recall,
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
# Combined TXT report (difficulty + ground truth + answers of all modes)
# =============================================================================

def _load_mode_records(out_dir: Path, mode: str) -> Dict[int, Dict[str, Any]]:
    """Load latest record per test_id from {out_dir}/{mode}/test_growntruth_type_{mode}.jsonl."""
    path = out_dir / mode / f"test_growntruth_type_{mode}.jsonl"
    recs: Dict[int, Dict[str, Any]] = {}
    if not path.exists():
        return recs
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            recs[int(obj["test_id"])] = obj
        except Exception:
            continue
    return recs


def all_modes_complete(items: List[GroundTruthItem], modes: List[str], out_dir: Path) -> bool:
    """True jika semua test pada semua mode sudah punya record di JSONL."""
    for mode in modes:
        recs = _load_mode_records(out_dir, mode)
        if any(it.test_id not in recs for it in items):
            return False
    return True


def write_combined_txt(
    items: List[GroundTruthItem],
    modes: List[str],
    out_dir: Path,
    out_path: Optional[Path] = None,
) -> Path:
    """Gabungkan label kesulitan, ground truth, dan jawaban semua mode ke satu file txt."""
    out_path = out_path or (out_dir / "q1_combined_all_modes.txt")
    mode_recs = {m: _load_mode_records(out_dir, m) for m in modes}

    def _ex(r: Optional[Dict[str, Any]]) -> str:
        if r is None:
            return "N/A"
        m = r.get("execution_match")
        return "N/A" if m is None else ("MATCH" if m else "MISMATCH")

    lines: List[str] = []
    lines.append(f"# Combined Q1 Results - generated {datetime.now():%Y-%m-%d %H:%M:%S}")
    lines.append(f"# Modes: {', '.join(modes)}")
    lines.append("")
    current_type = None
    for it in sorted(items, key=lambda x: x.test_id):
        if it.difficulty_type != current_type:
            current_type = it.difficulty_type
            lines.append(f"=== {current_type} ===")
            lines.append("")
        lines.append(f"TEST {it.test_id:03d}")
        lines.append(f"difficulty: {it.difficulty_type}")
        lines.append(f"question: {it.question}")
        lines.append(f"ground_truth: {it.gold_sql}")
        for m in modes:
            r = mode_recs[m].get(it.test_id)
            pred = (r.get("pred_sql") if r else "") or "(no answer)"
            lines.append(f"[{m}] ({_ex(r)}): {pred}")
            if r and r.get("error"):
                lines.append(f"[{m}] error: {r['error']}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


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
        help="Run only this mode (qd_splade / only_qd / only_splade / baseline). "
             "Default: semua 4 mode.",
    )
    parser.add_argument(
        "--test",
        type=int,
        default=0,
        help="Jalankan satu test_id saja (0 = semua).",
    )
    parser.add_argument("--top_k",              type=int, default=10)
    parser.add_argument("--top_k_tables",       type=int, default=5)
    parser.add_argument("--limit",              type=int, default=10)
    parser.add_argument("--reasoning_max_tokens", type=int, default=1024)
    parser.add_argument("--sql_max_tokens",     type=int, default=512)
    parser.add_argument("--ctx",               type=int, default=16384)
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
        "--query",
        type=str,
        default=None,
        help="Jalankan evaluasi berdasarkan text pertanyaan",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print final JSON ke stdout (tanpa progress bar/logging berlebih)",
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
    parser.add_argument(
        "--merge-only", dest="merge_only", action="store_true",
        help="Tidak menjalankan inferensi; hanya buat q1_combined_all_modes.txt dari JSONL yang ada.",
    )
    args = parser.parse_args()

    modes_to_run = ALL_MODES if args.mode is None else [args.mode]
    if args.mode is not None and args.mode not in MODE_FLAGS:
        if args.print_json:
            print(json.dumps({"error": f"Unknown mode: {args.mode}"}))
            return 1
        print(f"[ERROR] Unknown mode: {args.mode}. Choose from: {ALL_MODES}")
        return 1

    if args.print_json:
        # Redirect all standard prints to stderr, so stdout only has our final JSON
        original_stdout = sys.stdout
        sys.stdout = sys.stderr
    else:
        original_stdout = sys.stdout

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
            # Maybe it's in the backup 100 file?
            backup_path = Path(args.growntruth).parent / "growntruth_type_backup_100.txt"
            if backup_path.exists():
                backup_items = parse_groundtruth(backup_path)
                items = [i for i in backup_items if i.test_id == args.test]

    # Filter by query (dynamic eval)
    if args.query:
        q_lower = args.query.strip().lower()
        matched = [i for i in items if i.question.strip().lower() == q_lower]
        if not matched:
            backup_path = Path(args.growntruth).parent / "growntruth_type_backup_100.txt"
            if backup_path.exists():
                backup_items = parse_groundtruth(backup_path)
                matched = [i for i in backup_items if i.question.strip().lower() == q_lower]
        if not matched:
            print(json.dumps({"error": f"Query '{args.query}' tidak ditemukan di groundtruth."}))
            return 1
        items = [matched[0]]
        args.test = items[0].test_id
        # Force no resume to run it fresh
        args.no_resume = True
        if not items:
            print(f"[ERROR] TEST {args.test:02d} not found in ground truth.")
            return 1

    if args.merge_only:
        if all_modes_complete(items, modes_to_run, out_dir):
            print(f"[MERGE] Combined TXT: {write_combined_txt(items, modes_to_run, out_dir)}")
        else:
            print("[MERGE] Belum semua test/mode selesai; membuat file dengan data yang tersedia.")
            print(f"[MERGE] Combined TXT: {write_combined_txt(items, modes_to_run, out_dir)}")
        return 0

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
                  f"decomp_mode={MODE_FLAGS[mode]['decomp_mode']}")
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
                      f"decomp_ok={rec.decomp_parse_ok}  "
                      f"t_total={rec.total_latency_s:.2f}s")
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
            parse_rate = stats.get("decomp_parse_rate")
            parse_str  = f"{parse_rate*100:.1f}%" if parse_rate is not None else "N/A"
            rec_val = stats.get("avg_splade_recall")
            rec_str = f"{rec_val*100:.1f}%" if rec_val is not None else "N/A"

            print(f"\n  [{mode.upper()}]")
            print(f"    EX Rate              : {ex_str}  ({stats['ex_hits']}/{stats['ex_n_evaluated']} evaluated)")
            print(f"    Decomp Parse Rate    : {parse_str}")
            print(f"    SPLADE Column Recall : {rec_str}")
            print(f"    Avg Latency (total)  : {stats.get('avg_total_latency_s') or 'N/A'}s")
    else:
        print("\n[Q1 Evaluator] No records collected.")

    # Combined TXT: hanya dibuat jika semua test di semua mode sudah selesai
    if not args.query and all_modes_complete(items, modes_to_run, out_dir):
        combined = write_combined_txt(items, modes_to_run, out_dir)
        print(f"\n[Q1 Evaluator] Semua selesai → combined TXT: {combined}")
    else:
        print("\n[Q1 Evaluator] Belum semua test/mode selesai — combined TXT dilewati.")

    print(f"\n[Q1 Evaluator] DONE")
    if all_records:
        print(f"  Results saved in : {out_dir}/")

    if args.print_json and all_records:
        # Tulis JSON raw dari record ke original_stdout (untuk dipakai FE)
        # Gunakan list comprehension dengan asdict agar serialize-able
        out_list = [asdict(r) for r in all_records]
        original_stdout.write(json.dumps(out_list, ensure_ascii=False) + "\n")
        original_stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
