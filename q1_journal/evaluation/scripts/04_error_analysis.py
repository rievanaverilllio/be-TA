# -*- coding: utf-8 -*-
"""
error_analysis.py
-----------------
Script Analisis Kesalahan (Error Analysis) untuk penelitian Text-to-SQL.

Membaca output JSONL dari q1_evaluator.py (semua mode ablasi) lalu menghasilkan
laporan error analysis mendalam yang mencakup:

  1.  Taksonomi Kesalahan (Error Taxonomy)
  2.  Analisis Kegagalan Eksekusi (per mode & per difficulty)
  3.  Analisis CoT Decomposition
  4.  Analisis SPLADE Retrieval
  5.  Analisis Lintas Mode (Cross-Mode Analysis)
  6.  Analisis Komponen SQL (Component F1)
  7.  Contoh Kueri Representatif + Hard Cases
  --- Analisis mendalam (untuk jurnal) ---
  8.  Ringkasan statistik (Wilson 95% CI) + primary error (single-label)
  9.  Pesan error eksekusi, near-miss, bottleneck komponen SQL
  10. Kompleksitas gold SQL vs EX
  11. SPLADE mendalam: bucket recall, retrieval-vs-generation failure,
      identifier yang terlewat, pruning ratio, schema violation
  12. Query Decomposition mendalam: granularitas langkah, coverage, latensi
  13. Efek berpasangan (McNemar exact) + regresi/perbaikan + studi kasus
  14. Hard cases: konsistensi tipe error lintas mode
  15. Latensi per mode

Output (di results/error_analysis/):
  - error_analysis_{timestamp}.txt     laporan teks lengkap
  - error_analysis_detail_{timestamp}.csv  per kueri gagal
  - error_analysis_{timestamp}.json    machine-readable summary

Usage:
  python error_analysis.py                    # semua 4 mode
  python error_analysis.py --mode qd_splade   # satu mode saja
  python error_analysis.py --out ./mydir      # direktori output custom
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# =============================================================================
# Paths
# =============================================================================
SCRIPT_DIR   = Path(__file__).resolve().parent
EVAL_DIR     = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("script", "scripts") else SCRIPT_DIR
PROJECT_ROOT = EVAL_DIR.parent.parent  # = BE-text2sql
Q1_RESULTS   = PROJECT_ROOT / "q1_journal" / "inference" / "q1_results"
OUT_DIR      = EVAL_DIR / "results" / "04_error_analysis"

MODE_ORDER = ["baseline", "only_splade", "only_qd", "qd_splade"]
MODE_LABEL: Dict[str, str] = {
    "baseline":    "Baseline (Full Schema, No QD)",
    "only_splade": "SPLADE (Schema Filtered, No QD)",
    "only_qd":     "QD (Full Schema + QD)",
    "qd_splade":   "QD + SPLADE (Full Pipeline)",
}
MODE_SHORT: Dict[str, str] = {
    "baseline":    "Baseline",
    "only_splade": "SPLADE",
    "only_qd":     "QD",
    "qd_splade":   "QD + SPLADE",
}

# =============================================================================
# Error Taxonomy
# =============================================================================
class ET:
    EXEC_CRASH      = "EXEC_CRASH"
    SCHEMA_HALLUCIN = "SCHEMA_HALLUCINATION"
    WRONG_TABLE     = "WRONG_TABLE"
    MISSING_JOIN    = "MISSING_JOIN"
    WRONG_JOIN      = "WRONG_JOIN"
    WRONG_SELECT    = "WRONG_SELECT"
    WRONG_WHERE     = "WRONG_WHERE"
    WRONG_GROUP     = "WRONG_GROUP"
    WRONG_ORDER     = "WRONG_ORDER"
    WRONG_LIMIT     = "WRONG_LIMIT"
    RESULT_MISMATCH = "RESULT_MISMATCH"
    DECOMP_FAIL     = "DECOMP_FAIL"
    UNKNOWN         = "UNKNOWN"


ERR_DESC: Dict[str, str] = {
    ET.EXEC_CRASH:      "SQL prediksi tidak dapat dieksekusi (syntax/referensi tidak valid)",
    ET.SCHEMA_HALLUCIN: "Menggunakan tabel/kolom yang tidak ada di database",
    ET.WRONG_TABLE:     "Set tabel yang dipilih berbeda dari gold SQL",
    ET.MISSING_JOIN:    "Gold SQL memerlukan JOIN tetapi prediksi tidak ada JOIN",
    ET.WRONG_JOIN:      "Kondisi/tabel JOIN berbeda dari gold SQL",
    ET.WRONG_SELECT:    "Kolom SELECT berbeda dari gold SQL",
    ET.WRONG_WHERE:     "Kondisi WHERE berbeda dari gold SQL",
    ET.WRONG_GROUP:     "Ekspresi GROUP BY berbeda dari gold SQL",
    ET.WRONG_ORDER:     "Ekspresi ORDER BY berbeda dari gold SQL",
    ET.WRONG_LIMIT:     "Nilai LIMIT berbeda atau tidak ada pada prediksi",
    ET.RESULT_MISMATCH: "SQL valid & bisa dieksekusi, tetapi hasil berbeda dengan gold",
    ET.DECOMP_FAIL:     "Dekomposisi CoT gagal (decomp_parse_ok=False), langkah fallback ke []",
    ET.UNKNOWN:         "Penyebab kegagalan tidak dapat ditentukan",
}

# =============================================================================
# Data structures
# =============================================================================
@dataclass
class QRecord:
    test_id:               int
    mode:                  str
    difficulty_type:       str
    nl_query:              str
    gold_sql:              str
    pred_sql:              str
    pred_sql_exec_ok:      bool
    gold_sql_exec_ok:      bool
    execution_match:       bool
    error:                 str   = ""
    table_f1:              float = 0.0
    sel_f1:                float = 0.0
    joinon_f1:             float = 0.0
    where_f1:              float = 0.0
    group_f1:              float = 0.0
    order_f1:              float = 0.0
    limit_f1:              float = 0.0
    splade_latency_s:      float = 0.0
    reasoning_latency_s:   float = 0.0
    total_latency_s:       float = 0.0
    splade_recall:         float = 0.0
    splade_candidate_count: int  = 0
    decomp_parse_ok:       bool  = True
    n_steps:               int   = 0
    steps:                 str   = ""
    schema_violation_count: int  = 0
    schema_violation_types: str  = ""
    sql_prompt:            str   = ""
    sql_gen_latency_s:     float = 0.0
    error_types:           List[str] = field(default_factory=list)

# =============================================================================
# Helpers
# =============================================================================
def _f(v: Any, d: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _i(v: Any, d: int = 0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return d


def _b(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def _parse_sql_ast(sql: str):
    """Parse SQL string into a SQLGlot AST (MySQL dialect), tolerating truncated trailing fragments."""
    import sqlglot

    s = (sql or "").replace("`", "").strip().rstrip(";").replace("\\'", "''")
    if not s:
        return None
    try:
        return sqlglot.parse_one(s, read="mysql")
    except Exception:
        pass
    repaired = re.sub(
        r"\s+(?:(?:inner|left|right|full|cross)\s+)?join\s*\(\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    repaired = re.sub(r"\s+union(?:\s+all)?\s*$", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s+where\s+[^()]*\bin\s*\(\s*$", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s+where\s+[^()]*=\s*\(\s*$", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s+from\s*\(\s*$", "", repaired, flags=re.IGNORECASE)
    if repaired != s:
        try:
            return sqlglot.parse_one(repaired, read="mysql")
        except Exception:
            pass
    return None


def _has_join(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    return bool(ast is not None and ast.find(exp.Join) is not None)


def _has_where(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    return bool(ast is not None and ast.find(exp.Where) is not None)


def _has_group(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    return bool(ast is not None and ast.find(exp.Group) is not None)


def _has_order(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    return bool(ast is not None and ast.find(exp.Order) is not None)


def _has_limit(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    return bool(ast is not None and ast.find(exp.Limit) is not None)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"

# =============================================================================
# Error classification
# =============================================================================
def classify_errors(r: QRecord) -> List[str]:
    if r.execution_match:
        return []
    errors: List[str] = []
    if r.schema_violation_count > 0:
        errors.append(ET.SCHEMA_HALLUCIN)
    if not r.pred_sql_exec_ok and r.gold_sql_exec_ok:
        errors.append(ET.EXEC_CRASH)
    if not r.decomp_parse_ok and r.mode in ("only_qd", "qd_splade"):
        errors.append(ET.DECOMP_FAIL)
    if r.table_f1 < 0.5:
        errors.append(ET.WRONG_TABLE)
    gold_join = _has_join(r.gold_sql)
    pred_join = _has_join(r.pred_sql)
    if gold_join and not pred_join:
        errors.append(ET.MISSING_JOIN)
    elif gold_join and pred_join and r.joinon_f1 < 0.5:
        errors.append(ET.WRONG_JOIN)
    if r.sel_f1 < 0.5:
        errors.append(ET.WRONG_SELECT)
    if _has_where(r.gold_sql) and r.where_f1 < 0.5:
        errors.append(ET.WRONG_WHERE)
    if _has_group(r.gold_sql) and r.group_f1 < 0.5:
        errors.append(ET.WRONG_GROUP)
    if _has_order(r.gold_sql) and r.order_f1 < 0.5:
        errors.append(ET.WRONG_ORDER)
    if _has_limit(r.gold_sql) and r.limit_f1 < 0.5:
        errors.append(ET.WRONG_LIMIT)
    if r.pred_sql_exec_ok and r.gold_sql_exec_ok and ET.EXEC_CRASH not in errors:
        errors.append(ET.RESULT_MISMATCH)
    if not errors:
        errors.append(ET.UNKNOWN)
    return errors

# =============================================================================
# Load JSONL
# =============================================================================
def load_jsonl(mode: str) -> List[QRecord]:
    path = Q1_RESULTS / mode / f"test_growntruth_type_{mode}.jsonl"
    if not path.exists():
        print(f"[WARN] Tidak ditemukan: {path}")
        return []
    recs: List[QRecord] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(d, dict):
                continue
            if "execution_match" not in d or d.get("execution_match") is None:
                raise ValueError(
                    f"{path}: baris {len(recs) + 1} tidak memiliki execution_match. "
                    "Error analysis membutuhkan label EX yang sudah dievaluasi."
                )
            recs.append(QRecord(
                test_id               = _i(d.get("test_id")),
                mode                  = mode,  # nama folder mode menjadi kunci konsisten dengan CSV evaluasi
                difficulty_type       = d.get("difficulty_type", "Unknown"),
                nl_query              = d.get("nl_query", ""),
                gold_sql              = d.get("gold_sql", ""),
                pred_sql              = d.get("pred_sql", ""),
                pred_sql_exec_ok      = _b(d.get("pred_sql_exec_ok", False)),
                gold_sql_exec_ok      = _b(d.get("gold_sql_exec_ok", True)),
                execution_match       = _b(d.get("execution_match", False)),
                error                 = d.get("error", ""),
                splade_latency_s      = _f(d.get("splade_latency_s")),
                reasoning_latency_s   = _f(d.get("reasoning_latency_s")),
                total_latency_s       = _f(d.get("total_latency_s")),
                splade_recall         = _f(d.get("splade_recall")),
                splade_candidate_count= _i(d.get("splade_candidate_count")),
                decomp_parse_ok       = _b(d.get("decomp_parse_ok", True)),
                n_steps               = _i(d.get("n_steps")),
                steps                 = str(d.get("steps", "")),
                schema_violation_count= _i(d.get("schema_violation_count")),
                schema_violation_types= str(d.get("schema_violation_types", "")),
                sql_prompt            = str(d.get("sql_prompt", "") or ""),
                sql_gen_latency_s     = _f(d.get("sql_gen_latency_s")),
            ))
    return recs


def enrich_f1(
    all_recs: Dict[str, List[QRecord]],
    results_dir: Path,
) -> Tuple[int, int]:
    """Isi component F1 dari CSV evaluasi; laporkan jumlah cocok dan tidak cocok."""
    candidate_paths = [
        results_dir / "02_detail_per_query" / "detail_all_modes.csv",
        results_dir / "evaluasi_q1_all_modes_detail.csv",
    ]
    candidate_paths.extend(
        results_dir / "05_by_mode" / mode / "detail.csv"
        for mode in all_recs
    )

    lookup: Dict[Tuple[int, str], Dict[str, str]] = {}
    loaded_paths: List[Path] = []
    for csv_path in candidate_paths:
        if not csv_path.exists():
            continue
        try:
            with open(csv_path, encoding="utf-8-sig", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    tid = _i(row.get("test_id", 0))
                    mode = (row.get("mode") or "").strip()
                    if mode:
                        lookup[(tid, mode)] = row
            loaded_paths.append(csv_path)
        except Exception as e:
            print(f"[WARN] Gagal membaca CSV detail {csv_path}: {e}")

    if not loaded_paths:
        print(
            "[ERROR] CSV detail evaluasi tidak ditemukan. "
            f"Periksa direktori hasil evaluasi: {results_dir}"
        )
        return 0, sum(len(recs) for recs in all_recs.values())

    print("[INFO] CSV detail F1 yang digunakan:")
    for path in loaded_paths:
        print(f"  - {path}")

    matched = 0
    missing_keys: List[Tuple[int, str]] = []
    for mode, recs in all_recs.items():
        for r in recs:
            row = lookup.get((r.test_id, mode))
            if not row:
                missing_keys.append((r.test_id, mode))
                continue
            r.table_f1  = _f(row.get("table_f1", 0))
            r.sel_f1    = _f(row.get("sel_f1", 0))
            r.joinon_f1 = _f(row.get("joinon_f1", 0))
            r.where_f1  = _f(row.get("where_f1", 0))
            r.group_f1  = _f(row.get("group_f1", 0))
            r.order_f1  = _f(row.get("order_f1", 0))
            r.limit_f1  = _f(row.get("limit_f1", 0))
            matched += 1

    if missing_keys:
        preview = ", ".join(f"{mode}:test_id={tid}" for tid, mode in missing_keys[:8])
        print(
            f"[ERROR] Component F1 tidak ditemukan untuk {len(missing_keys)} record "
            f"({preview}). Periksa kecocokan test_id, nama mode, dan folder hasil evaluasi."
        )
    return matched, len(missing_keys)


# =============================================================================
# Analysis
# =============================================================================
def analyze_mode(recs: List[QRecord]) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {}
    failed  = [r for r in recs if not r.execution_match]
    success = [r for r in recs if  r.execution_match]
    for r in failed:
        r.error_types = classify_errors(r)

    err_ctr: Counter = Counter()
    for r in failed:
        for et in r.error_types:
            err_ctr[et] += 1

    diffs = sorted(set(r.difficulty_type for r in recs))
    by_diff: Dict[str, Any] = {}
    for diff in diffs:
        sub   = [r for r in recs if r.difficulty_type == diff]
        sub_f = [r for r in sub  if not r.execution_match]
        ec: Counter = Counter()
        for r in sub_f:
            for et in r.error_types:
                ec[et] += 1
        by_diff[diff] = {
            "n": len(sub), "n_failed": len(sub_f),
            "n_success": len(sub) - len(sub_f),
            "ex_rate": round((len(sub) - len(sub_f)) / len(sub), 4) if sub else 0,
            "error_counts": dict(ec.most_common()),
        }

    # SPLADE stats
    splade_stats: Optional[Dict] = None
    if any(r.splade_latency_s > 0 for r in recs):
        hi = [r for r in recs if r.splade_recall >= 0.8]
        lo = [r for r in recs if r.splade_recall <  0.8]
        splade_stats = {
            "avg_recall":       round(sum(r.splade_recall for r in recs) / n, 4),
            "high_recall_n":    len(hi),
            "high_recall_ex":   sum(1 for r in hi if r.execution_match),
            "high_recall_rate": round(sum(1 for r in hi if r.execution_match) / len(hi), 4) if hi else 0,
            "low_recall_n":     len(lo),
            "low_recall_ex":    sum(1 for r in lo if r.execution_match),
            "low_recall_rate":  round(sum(1 for r in lo if r.execution_match) / len(lo), 4) if lo else 0,
        }

    # CoT stats
    cot_stats: Optional[Dict] = None
    if any(r.reasoning_latency_s > 0 for r in recs):
        dok  = [r for r in recs if  r.decomp_parse_ok]
        dfail= [r for r in recs if not r.decomp_parse_ok]
        steps_data: Dict[int, List[int]] = defaultdict(lambda: [0, 0])
        for r in recs:
            ns = min(r.n_steps, 4)
            steps_data[ns][0] += 1
            if r.execution_match:
                steps_data[ns][1] += 1
        cot_stats = {
            "decomp_ok_n":      len(dok),
            "decomp_ok_ex":     sum(1 for r in dok  if r.execution_match),
            "decomp_ok_rate":   round(sum(1 for r in dok  if r.execution_match) / len(dok),  4) if dok  else 0,
            "decomp_fail_n":    len(dfail),
            "decomp_fail_ex":   sum(1 for r in dfail if r.execution_match),
            "decomp_fail_rate": round(sum(1 for r in dfail if r.execution_match) / len(dfail), 4) if dfail else 0,
            "by_n_steps": {
                k: {"n": v[0], "success": v[1],
                    "rate": round(v[1] / v[0], 4) if v[0] else 0}
                for k, v in sorted(steps_data.items())
            },
        }

    # Examples
    examples: Dict[str, List[Dict]] = {}
    for r in failed:
        for et in r.error_types:
            lst = examples.setdefault(et, [])
            if len(lst) < 2:
                lst.append({
                    "test_id": r.test_id,
                    "difficulty": r.difficulty_type,
                    "nl_query": r.nl_query,
                    "gold_sql": r.gold_sql,
                    "pred_sql": r.pred_sql,
                    "exec_pred": r.pred_sql_exec_ok,
                    "decomp_ok": r.decomp_parse_ok,
                    "n_steps": r.n_steps,
                    "splade_recall": r.splade_recall,
                })

    return {
        "n_total":         n,
        "n_success":       len(success),
        "n_failed":        len(failed),
        "ex_rate":         round(len(success) / n, 4),
        "error_counts":    dict(err_ctr.most_common()),
        "by_difficulty":   by_diff,
        "splade_stats":    splade_stats,
        "cot_stats":       cot_stats,
        "examples":        examples,
        "failed_ids":      sorted(r.test_id for r in failed),
        "_failed_recs":    failed,
    }


def cross_analysis(
    mode_ana: Dict[str, Dict],
    all_recs: Dict[str, List[QRecord]],
) -> Dict[str, Any]:
    modes = [m for m in MODE_ORDER if m in mode_ana]
    id_res: Dict[int, Dict[str, bool]] = defaultdict(dict)
    for m, recs in all_recs.items():
        for r in recs:
            id_res[r.test_id][m] = r.execution_match

    # Hard/easy and exclusive outcomes are only meaningful for IDs present in every mode.
    complete_ids = sorted(
        tid for tid, res in id_res.items()
        if all(m in res for m in modes)
    )
    hard = [tid for tid in complete_ids if not any(id_res[tid][m] for m in modes)]
    easy = [tid for tid in complete_ids if all(id_res[tid][m] for m in modes)]

    mode_only_fail: Dict[str, List[int]] = {}
    mode_only_ok: Dict[str, List[int]] = {}
    for m in modes:
        if len(modes) < 2:
            mode_only_fail[m] = []
            mode_only_ok[m] = []
            continue
        mode_only_fail[m] = sorted(
            tid for tid in complete_ids
            if not id_res[tid][m] and all(id_res[tid][x] for x in modes if x != m)
        )
        mode_only_ok[m] = sorted(
            tid for tid in complete_ids
            if id_res[tid][m] and all(not id_res[tid][x] for x in modes if x != m)
        )

    win_mat: Dict[str, Dict[str, int]] = {}
    for m1 in modes:
        win_mat[m1] = {}
        for m2 in modes:
            if m1 == m2:
                win_mat[m1][m2] = 0
            else:
                pair_ids = [
                    tid for tid, res in id_res.items()
                    if m1 in res and m2 in res
                ]
                win_mat[m1][m2] = sum(
                    1 for tid in pair_ids
                    if id_res[tid][m1] and not id_res[tid][m2]
                )

    improvement: Dict[str, Dict[str, int]] = {}
    if "baseline" in modes:
        for m in modes:
            if m == "baseline":
                continue
            common_ids = [
                tid for tid, res in id_res.items()
                if "baseline" in res and m in res
            ]
            improvement[m] = {
                "n_paired": len(common_ids),
                "regression": sum(
                    1 for tid in common_ids
                    if id_res[tid]["baseline"] and not id_res[tid][m]
                ),
                "improvement": sum(
                    1 for tid in common_ids
                    if not id_res[tid]["baseline"] and id_res[tid][m]
                ),
                "both_correct": sum(
                    1 for tid in common_ids
                    if id_res[tid]["baseline"] and id_res[tid][m]
                ),
                "both_wrong": sum(
                    1 for tid in common_ids
                    if not id_res[tid]["baseline"] and not id_res[tid][m]
                ),
            }

    return {
        "n_complete_ids": len(complete_ids),
        "hard_cases": hard,
        "easy_cases": easy,
        "mode_only_fail": mode_only_fail,
        "mode_only_ok": mode_only_ok,
        "win_matrix": win_mat,
        "improvement_vs_baseline": improvement,
    }


# =============================================================================
# Report
# =============================================================================
S1 = "=" * 72
S2 = "-" * 72


# =============================================================================
# Deep analysis (journal-grade)
# =============================================================================
PRIMARY_PRIORITY = [
    ET.EXEC_CRASH, ET.SCHEMA_HALLUCIN, ET.MISSING_JOIN, ET.WRONG_TABLE, ET.WRONG_JOIN,
    ET.WRONG_WHERE, ET.WRONG_SELECT, ET.WRONG_GROUP, ET.WRONG_ORDER, ET.WRONG_LIMIT,
    ET.RESULT_MISMATCH, ET.UNKNOWN,
]

COMP_FIELDS = [
    ("table_f1", "TABLE"), ("sel_f1", "SELECT"), ("joinon_f1", "JOIN ON"),
    ("where_f1", "WHERE"), ("group_f1", "GROUP BY"), ("order_f1", "ORDER BY"),
    ("limit_f1", "LIMIT"),
]

PAIRS = [
    ("Efek SPLADE pada Full Schema tanpa CoT (B vs A)", "baseline",    "only_splade"),
    ("Efek CoT pada Full Schema (C vs A)",              "baseline",    "only_qd"),
    ("Efek CoT pada SPLADE (E vs B)",                   "only_splade", "qd_splade"),
    ("Efek SPLADE pada CoT (E vs C)",                   "only_qd",     "qd_splade"),
    ("Pipeline penuh vs Baseline (E vs A)",             "baseline",    "qd_splade"),
]

COMPLEXITY_ORDER = {
    "joins":       ["0 JOIN", "1 JOIN", "2+ JOIN"],
    "nested":      ["flat", "nested"],
    "aggregation": ["no-agg", "agg"],
    "clauses":     ["1-2", "3-4", "5+"],
}


def _mean(xs) -> Optional[float]:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _rate(k: int, n: int) -> Optional[float]:
    return round(k / n, 4) if n else None


def _grp(recs: List[QRecord]) -> Dict[str, Any]:
    n = len(recs)
    k = sum(1 for r in recs if r.execution_match)
    return {"n": n, "ex": k, "rate": _rate(k, n)}


def _tok(text: str) -> Set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text or "")}


def _schema_part(prompt: str) -> str:
    """Bagian skema dari prompt (sebelum '### Question'), agar kata pada pertanyaan tidak dihitung."""
    return (prompt or "").split("### Question")[0]


def _covered(ident: str, words: Set[str]) -> bool:
    """Identifier snake_case dianggap tercakup bila semua bagiannya muncul di teks NL (toleran plural)."""
    parts = [p for p in ident.lower().split("_") if p]
    return bool(parts) and all(p in words or p.rstrip("s") in words or p + "s" in words for p in parts)


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)


def primary_error(r: QRecord) -> str:
    for et in PRIMARY_PRIORITY:
        if et in r.error_types:
            return et
    return ET.UNKNOWN


def exec_error_category(msg: str) -> str:
    s = (msg or "").lower()
    if not s:
        return "no_message"
    rules = [
        (r"no such column|unknown column|column .* does not exist|no column named", "unknown_column"),
        (r"no such table|unknown table|relation .* does not exist|table .* doesn't exist", "unknown_table"),
        (r"ambiguous", "ambiguous_column"),
        (r"syntax|near \"", "syntax_error"),
        (r"timeout|timed out|interrupted", "timeout"),
        (r"misuse|aggregate", "aggregate_misuse"),
    ]
    for pat, lab in rules:
        if re.search(pat, s):
            return lab
    return "other"


def gold_features(sql: str) -> Dict[str, Any]:
    from sqlglot import exp
    ast = _parse_sql_ast(sql or "")
    if ast is None:
        return {"n_join": 0, "n_sub": 0, "agg": False, "clauses": 1}
    n_join = len(list(ast.find_all(exp.Join)))
    n_sub = max(0, len(list(ast.find_all(exp.Select))) - 1)
    agg = ast.find(exp.AggFunc) is not None
    having = ast.find(exp.Having) is not None
    clauses = (
        1
        + (n_join > 0)
        + (ast.find(exp.Where) is not None)
        + (ast.find(exp.Group) is not None)
        + having
        + (ast.find(exp.Order) is not None)
        + (ast.find(exp.Limit) is not None)
        + (n_sub > 0)
    )
    return {"n_join": n_join, "n_sub": n_sub, "agg": agg, "clauses": int(clauses)}


def complexity_labels(sql: str) -> Dict[str, str]:
    f = gold_features(sql)
    j = f["n_join"]
    c = f["clauses"]
    return {
        "joins":       "0 JOIN" if j == 0 else ("1 JOIN" if j == 1 else "2+ JOIN"),
        "nested":      "nested" if f["n_sub"] > 0 else "flat",
        "aggregation": "agg" if f["agg"] else "no-agg",
        "clauses":     "1-2" if c <= 2 else ("3-4" if c <= 4 else "5+"),
    }


def comp_relevant(r: QRecord, f: str) -> bool:
    if f in ("table_f1", "sel_f1"):
        return True
    fn = {"joinon_f1": _has_join, "where_f1": _has_where, "group_f1": _has_group,
          "order_f1": _has_order, "limit_f1": _has_limit}.get(f)
    return bool(fn and (fn(r.gold_sql) or fn(r.pred_sql)))


def record_mean_f1(r: QRecord) -> Optional[float]:
    return _mean(getattr(r, f) for f, _ in COMP_FIELDS if comp_relevant(r, f))


def deep_analysis(all_recs: Dict[str, List[QRecord]]) -> Dict[str, Any]:
    """Analisis mendalam. Harus dipanggil SETELAH analyze_mode (error_types terisi)."""
    from sqlglot import exp

    modes = [m for m in MODE_ORDER if m in all_recs]
    by_id = {m: {r.test_id: r for r in all_recs[m]} for m in modes}
    base_prompt_len: Dict[int, int] = {}
    vocab: Dict[int, Set[str]] = {}
    for tid, r in by_id.get("baseline", {}).items():
        vocab[tid] = _tok(_schema_part(r.sql_prompt))
        base_prompt_len[tid] = len(_schema_part(r.sql_prompt))

    def gold_ids(r: QRecord) -> Optional[Set[str]]:
        v = vocab.get(r.test_id)
        if not v:
            return None
        ast = _parse_sql_ast(r.gold_sql)
        if ast is None:
            return set()
        ast_idents = (
            {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
            | {c.name.lower() for c in ast.find_all(exp.Column) if c.name and c.name != "*"}
        )
        return ast_idents & v

    def missing_ids(r: QRecord) -> Optional[List[str]]:
        g = gold_ids(r)
        if g is None or not r.sql_prompt:
            return None
        return sorted(g - _tok(_schema_part(r.sql_prompt)))

    D: Dict[str, Any] = {"modes": modes}

    # 8. overview + primary error
    D["overview"] = {}
    for m in modes:
        recs = all_recs[m]
        n, k = len(recs), sum(1 for r in recs if r.execution_match)
        lo, hi = wilson_ci(k, n)
        failed = [r for r in recs if not r.execution_match]
        pc = Counter(primary_error(r) for r in failed)
        D["overview"][m] = {
            "n": n, "ex": k, "rate": _rate(k, n),
            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "primary_errors": dict(pc.most_common()),
        }

    # 9. exec messages, near-miss, bottleneck
    D["exec_error_msgs"] = {}
    D["component_bottleneck"] = {}
    D["near_miss"] = {}
    for m in modes:
        failed = [r for r in all_recs[m] if not r.execution_match]
        D["exec_error_msgs"][m] = dict(Counter(
            exec_error_category(r.error) for r in failed if not r.pred_sql_exec_ok
        ).most_common())
        row = {}
        for f, lab in COMP_FIELDS:
            rel = [r for r in failed if comp_relevant(r, f)]
            row[lab] = {
                "n": len(rel),
                "mean_f1": _mean(getattr(r, f) for r in rel),
                "low_rate": _rate(sum(1 for r in rel if getattr(r, f) < 0.5), len(rel)),
            }
        D["component_bottleneck"][m] = row
        nm = [r.test_id for r in failed
              if r.pred_sql_exec_ok and (record_mean_f1(r) or 0) >= 0.9]
        D["near_miss"][m] = {"n": len(nm), "ids": nm[:20],
                             "share_of_failed": _rate(len(nm), len(failed))}

    # 10. complexity
    D["complexity_order"] = COMPLEXITY_ORDER
    D["complexity"] = {}
    for m in modes:
        groups: Dict[str, Dict[str, List[QRecord]]] = defaultdict(lambda: defaultdict(list))
        for r in all_recs[m]:
            for dim, lab in complexity_labels(r.gold_sql).items():
                groups[dim][lab].append(r)
        D["complexity"][m] = {
            dim: {lab: _grp(groups[dim].get(lab, [])) for lab in COMPLEXITY_ORDER[dim]}
            for dim in COMPLEXITY_ORDER
        }

    # 11. SPLADE deep
    buckets_def = [
        ("1.00",      lambda x: x >= 0.999),
        ("0.80-0.99", lambda x: 0.8 <= x < 0.999),
        ("0.50-0.79", lambda x: 0.5 <= x < 0.8),
        ("<0.50",     lambda x: x < 0.5),
    ]
    D["splade"] = {}
    for m in ("only_splade", "qd_splade"):
        if m not in all_recs:
            continue
        recs = all_recs[m]
        failed = [r for r in recs if not r.execution_match]
        mf = [(r, missing_ids(r)) for r in failed]
        mf = [(r, mi) for r, mi in mf if mi is not None]
        retr = [r for r, mi in mf if mi]
        gen = [r for r, mi in mf if not mi]
        succ_known = [r for r in recs if r.execution_match and missing_ids(r) is not None]
        succ_miss = [r for r in succ_known if missing_ids(r)]
        red = [1 - len(_schema_part(r.sql_prompt)) / base_prompt_len[r.test_id]
               for r in recs if base_prompt_len.get(r.test_id) and r.sql_prompt]
        rec1_miss = [r for r in recs if r.splade_recall >= 0.999 and missing_ids(r)]
        D["splade"][m] = {
            "buckets": {lab: _grp([r for r in recs if f(r.splade_recall)])
                        for lab, f in buckets_def},
            "pearson_recall_vs_ex": _pearson([r.splade_recall for r in recs],
                                             [1.0 if r.execution_match else 0.0 for r in recs]),
            "mean_candidates_success": _mean(r.splade_candidate_count for r in recs if r.execution_match),
            "mean_candidates_failed":  _mean(r.splade_candidate_count for r in failed),
            "mean_recall_by_difficulty": {
                d: _mean(r.splade_recall for r in recs if r.difficulty_type == d)
                for d in sorted({r.difficulty_type for r in recs})
            },
            "failed_with_identifier_known": len(mf),
            "failed_retrieval_induced": len(retr),
            "failed_generation_induced": len(gen),
            "success_known": len(succ_known),
            "success_despite_missing": len(succ_miss),
            "top_missed_identifiers": dict(Counter(x for _, mi in mf for x in mi).most_common(10)),
            "mean_prompt_reduction": _mean(red),
            "recall1_but_prompt_missing_n": len(rec1_miss),
            "recall1_but_prompt_missing_ids": [r.test_id for r in rec1_miss][:15],
        }
    D["schema_violation"] = {}
    for m in modes:
        recs = all_recs[m]
        v = [r for r in recs if r.schema_violation_count > 0]
        types = Counter(
            t.strip() for r in v for t in re.split(r"[;,|]", r.schema_violation_types) if t.strip()
        )
        D["schema_violation"][m] = {
            "n_records": len(v), "rate": _rate(len(v), len(recs)),
            "ex_rate_when_violation": _rate(sum(1 for r in v if r.execution_match), len(v)),
            "types": dict(types.most_common(10)),
        }

    # 12. QD deep
    D["qd"] = {}
    for m in ("only_qd", "qd_splade"):
        if m not in all_recs:
            continue
        recs = all_recs[m]
        by_diff = {}
        for d in sorted({r.difficulty_type for r in recs}):
            sub = [r for r in recs if r.difficulty_type == d]
            by_diff[d] = {
                "n": len(sub),
                "mean_steps": _mean(r.n_steps for r in sub),
                "decomp_fail_rate": _rate(sum(1 for r in sub if not r.decomp_parse_ok), len(sub)),
                "ex_rate": _rate(sum(1 for r in sub if r.execution_match), len(sub)),
            }
        gran: Dict[str, List[QRecord]] = {"under (steps < clauses)": [],
                                          "aligned (steps = clauses)": [],
                                          "over (steps > clauses)": []}
        for r in recs:
            cc = gold_features(r.gold_sql)["clauses"]
            key = ("under (steps < clauses)" if r.n_steps < cc else
                   "aligned (steps = clauses)" if r.n_steps == cc else "over (steps > clauses)")
            gran[key].append(r)
        hi_cov: List[QRecord] = []
        lo_cov: List[QRecord] = []
        for r in recs:
            g = gold_ids(r)
            if not g:
                continue
            words = _tok(r.steps)
            cov = sum(1 for x in g if _covered(x, words)) / len(g)
            (hi_cov if cov >= 0.5 else lo_cov).append(r)
        succ = [r for r in recs if r.execution_match]
        fail = [r for r in recs if not r.execution_match]
        D["qd"][m] = {
            "by_difficulty": by_diff,
            "granularity": {k: _grp(v) for k, v in gran.items()},
            "coverage_high": _grp(hi_cov), "coverage_low": _grp(lo_cov),
            "mean_steps_success": _mean(r.n_steps for r in succ),
            "mean_steps_failed":  _mean(r.n_steps for r in fail),
            "mean_reasoning_latency_s": _mean(r.reasoning_latency_s for r in recs),
        }

    # 13. paired effects
    def case(ra: QRecord, rb: QRecord) -> Dict[str, Any]:
        return {
            "test_id": rb.test_id, "difficulty": rb.difficulty_type, "nl_query": rb.nl_query,
            "gold_sql": rb.gold_sql, "pred_a": ra.pred_sql, "pred_b": rb.pred_sql,
            "error_types_a": ra.error_types, "error_types_b": rb.error_types,
            "recall_b": rb.splade_recall, "missing_ids_b": missing_ids(rb),
            "n_steps_b": rb.n_steps, "steps_b": rb.steps[:400], "decomp_ok_b": rb.decomp_parse_ok,
        }

    D["paired"] = []
    for title, a, b in PAIRS:
        if a not in by_id or b not in by_id:
            continue
        ids = sorted(set(by_id[a]) & set(by_id[b]))
        both = neither = 0
        reg: List[Tuple[QRecord, QRecord]] = []
        imp: List[Tuple[QRecord, QRecord]] = []
        for tid in ids:
            ra, rb = by_id[a][tid], by_id[b][tid]
            if ra.execution_match and rb.execution_match:
                both += 1
            elif ra.execution_match:
                reg.append((ra, rb))
            elif rb.execution_match:
                imp.append((ra, rb))
            else:
                neither += 1
        has_sp = b in ("only_splade", "qd_splade")
        has_cot = b in ("only_qd", "qd_splade")

        def diag(pairs: List[Tuple[QRecord, QRecord]]) -> Dict[str, Any]:
            rbs = [rb for _, rb in pairs]
            return {
                "n": len(rbs),
                "mean_recall": _mean(r.splade_recall for r in rbs) if has_sp else None,
                "mean_steps": _mean(r.n_steps for r in rbs) if has_cot else None,
                "decomp_fail_rate": _rate(sum(1 for r in rbs if not r.decomp_parse_ok), len(rbs)) if has_cot else None,
            }

        D["paired"].append({
            "title": title, "a": a, "b": b, "n_paired": len(ids),
            "both_correct": both, "both_wrong": neither,
            "regression": len(reg), "improvement": len(imp),
            "net_gain": len(imp) - len(reg),
            "mcnemar_p": round(mcnemar_exact(len(reg), len(imp)), 4),
            "regression_by_difficulty": dict(Counter(rb.difficulty_type for _, rb in reg)),
            "improvement_by_difficulty": dict(Counter(rb.difficulty_type for _, rb in imp)),
            "regression_primary_errors": dict(Counter(primary_error(rb) for _, rb in reg).most_common()),
            "improvement_fixed_errors": dict(Counter(primary_error(ra) for ra, _ in imp).most_common()),
            "diag_regression": diag(reg), "diag_improvement": diag(imp),
            "cases_regression": [case(ra, rb) for ra, rb in reg[:3]],
            "cases_improvement": [case(ra, rb) for ra, rb in imp[:2]],
        })

    # 14. hard cases
    all_ids = sorted(set.intersection(*[set(by_id[m]) for m in modes])) if modes else []
    hard = [t for t in all_ids if all(not by_id[m][t].execution_match for m in modes)]
    prim_by_mode = {t: {m: primary_error(by_id[m][t]) for m in modes} for t in hard}
    consistent = [t for t in hard if len(set(prim_by_mode[t].values())) == 1]
    ref = by_id[modes[-1]] if modes else {}
    D["hard"] = {
        "n": len(hard),
        "by_difficulty": dict(Counter(by_id[modes[0]][t].difficulty_type for t in hard)),
        "consistent_primary_error_n": len(consistent),
        "consistent_primary_error_dist": dict(Counter(prim_by_mode[t][modes[0]] for t in consistent).most_common()),
        "primary_error_dist_last_mode": dict(Counter(prim_by_mode[t][modes[-1]] for t in hard).most_common()),
        "mean_clauses_hard": _mean(gold_features(by_id[modes[0]][t].gold_sql)["clauses"] for t in hard),
        "mean_clauses_all":  _mean(gold_features(by_id[modes[0]][t].gold_sql)["clauses"] for t in all_ids),
        "join_share_hard": _rate(sum(1 for t in hard if _has_join(by_id[modes[0]][t].gold_sql)), len(hard)),
        "join_share_all":  _rate(sum(1 for t in all_ids if _has_join(by_id[modes[0]][t].gold_sql)), len(all_ids)),
        "examples": [
            {"test_id": t, "difficulty": ref[t].difficulty_type, "nl_query": ref[t].nl_query,
             "gold_sql": ref[t].gold_sql, "pred_sql_last_mode": ref[t].pred_sql,
             "primary_by_mode": prim_by_mode[t]}
            for t in hard[:8]
        ],
    }

    # 15. latency
    D["latency"] = {}
    for m in modes:
        recs = all_recs[m]
        D["latency"][m] = {
            "mean_total": _mean(r.total_latency_s for r in recs),
            "mean_splade": _mean(r.splade_latency_s for r in recs),
            "mean_reasoning": _mean(r.reasoning_latency_s for r in recs),
            "mean_sqlgen": _mean(r.sql_gen_latency_s for r in recs),
            "mean_total_success": _mean(r.total_latency_s for r in recs if r.execution_match),
            "mean_total_failed": _mean(r.total_latency_s for r in recs if not r.execution_match),
        }
    return D


def write_deep_report(fh, D: Dict[str, Any]) -> None:
    modes = D["modes"]

    def W(s: str = "") -> None:
        fh.write(s + "\n")

    def P(x: Optional[float]) -> str:
        return "n/a" if x is None else _pct(x)

    def N(x: Optional[float], d: int = 3) -> str:
        return "n/a" if x is None else f"{x:.{d}f}"

    def L(m: str) -> str:
        return MODE_LABEL.get(m, m)

    def head(t: str) -> None:
        W(S1); W(f"  {t}"); W(S1); W()

    def grp_line(lab: str, g: Dict[str, Any]) -> str:
        return f"    {lab:<28} n={g['n']:<4} EX={g['ex']:<4} rate={P(g['rate'])}"

    # ---- 8
    head("SECTION 8 — Ringkasan Statistik (Wilson 95% CI) & Primary Error (single-label)")
    W("  Primary error = satu label per kueri gagal, berdasarkan prioritas:")
    W("  " + " > ".join(PRIMARY_PRIORITY))
    W()
    for m in modes:
        o = D["overview"][m]
        W(f"  {L(m)}")
        W(f"    EX = {o['ex']}/{o['n']} = {P(o['rate'])}   95% CI [{P(o['ci_lo'])}, {P(o['ci_hi'])}]")
        nf = o["n"] - o["ex"]
        for et, c in o["primary_errors"].items():
            W(f"      {et:<22} {c:>3}  ({c / nf * 100:5.1f}% dari gagal)" if nf else "")
        W()

    # ---- 9
    head("SECTION 9 — Pesan Error Eksekusi, Near-Miss, Bottleneck Komponen SQL")
    for m in modes:
        W(f"  {L(m)}")
        msgs = D["exec_error_msgs"][m]
        W("    Kategori pesan error eksekusi (pred tidak bisa dieksekusi): "
          + (", ".join(f"{k}={v}" for k, v in msgs.items()) if msgs else "-"))
        nm = D["near_miss"][m]
        W(f"    Near-miss (gagal EX, SQL valid, mean F1 komponen >= 0.9): {nm['n']} "
          f"({P(nm['share_of_failed'])} dari gagal)  IDs: {nm['ids'][:10]}")
        W(f"    {'Komponen':<10} {'n(rel)':>7} {'mean F1':>8} {'F1<0.5':>8}   (hanya kueri gagal)")
        for lab, v in D["component_bottleneck"][m].items():
            W(f"    {lab:<10} {v['n']:>7} {N(v['mean_f1']):>8} {P(v['low_rate']):>8}")
        W()
    W("  Catatan: near-miss tinggi mengindikasikan SQL ekuivalen secara semantik namun")
    W("  dinilai salah oleh EX (mis. alias/urutan kolom) -> ancaman validitas evaluasi.")
    W()

    # ---- 10
    head("SECTION 10 — Kompleksitas Gold SQL vs Execution Accuracy")
    for dim, labs in D["complexity_order"].items():
        W(f"  Dimensi: {dim}")
        W(f"    {'Kelompok':<14}" + "".join(f"{m[:11]:>14}" for m in modes))
        for lab in labs:
            row = f"    {lab:<14}"
            for m in modes:
                g = D["complexity"][m][dim][lab]
                row += f"{(P(g['rate']) + ' (' + str(g['n']) + ')'):>14}"
            W(row)
        W()

    # ---- 11
    head("SECTION 11 — Analisis Mendalam SPLADE")
    for m, s in D["splade"].items():
        W(f"  {L(m)}")
        W("    EX berdasarkan bucket column-recall:")
        for lab, g in s["buckets"].items():
            W(grp_line("recall " + lab, g))
        pr = s["pearson_recall_vs_ex"]
        W(f"    Korelasi Pearson recall vs EX (point-biserial) : {N(pr)}")
        W(f"    Rata-rata kandidat  sukses={N(s['mean_candidates_success'], 1)}  gagal={N(s['mean_candidates_failed'], 1)}")
        W(f"    Penghematan panjang prompt vs full schema : {P(s['mean_prompt_reduction'])}")
        W(f"    Kueri recall=1.00 namun identifier gold tidak ada di prompt : "
          f"{s['recall1_but_prompt_missing_n']}  IDs: {s['recall1_but_prompt_missing_ids']}")
        W("    Recall rata-rata per difficulty: "
          + ", ".join(f"{d}={N(v)}" for d, v in s["mean_recall_by_difficulty"].items()))
        k = s["failed_with_identifier_known"]
        if k:
            W(f"    Dekomposisi penyebab kegagalan (berbasis identifier gold schema, n={k}):")
            W(f"      Retrieval-induced  (ada identifier gold hilang dari prompt) : "
              f"{s['failed_retrieval_induced']} ({s['failed_retrieval_induced'] / k * 100:.1f}%)")
            W(f"      Generation-induced (semua identifier ada, SQL tetap salah)  : "
              f"{s['failed_generation_induced']} ({s['failed_generation_induced'] / k * 100:.1f}%)")
            W(f"      Sukses walau identifier hilang (robustness): "
              f"{s['success_despite_missing']}/{s['success_known']}")
            W("      Identifier paling sering terlewat: "
              + (", ".join(f"{a}({b})" for a, b in s["top_missed_identifiers"].items()) or "-"))
        else:
            W("    (Identifier gold tidak dapat dihitung: sql_prompt baseline tidak tersedia)")
        W()
    W("  Schema violation (hallucination) per mode:")
    for m in modes:
        v = D["schema_violation"][m]
        W(f"    {m:<12} kueri={v['n_records']:<3} rate={P(v['rate'])}  "
          f"EX saat violasi={P(v['ex_rate_when_violation'])}  tipe={v['types'] or '-'}")
    W()

    # ---- 12
    head("SECTION 12 — Analisis Mendalam Query Decomposition (CoT)")
    for m, s in D["qd"].items():
        W(f"  {L(m)}")
        W(f"    {'Difficulty':<24} {'n':>4} {'mean steps':>11} {'decomp fail':>12} {'EX':>8}")
        for d, v in s["by_difficulty"].items():
            W(f"    {d:<24} {v['n']:>4} {N(v['mean_steps'], 2):>11} {P(v['decomp_fail_rate']):>12} {P(v['ex_rate']):>8}")
        W("    Granularitas langkah vs jumlah klausa gold SQL:")
        for lab, g in s["granularity"].items():
            W(grp_line(lab, g))
        W("    Coverage identifier gold pada langkah CoT:")
        W(grp_line("coverage >= 0.5", s["coverage_high"]))
        W(grp_line("coverage <  0.5", s["coverage_low"]))
        W(f"    Rata-rata n_steps  sukses={N(s['mean_steps_success'], 2)}  gagal={N(s['mean_steps_failed'], 2)}")
        W(f"    Rata-rata latensi reasoning : {N(s['mean_reasoning_latency_s'], 1)} s")
        W()

    # ---- 13
    head("SECTION 13 — Efek Berpasangan (McNemar exact), Regresi & Perbaikan")
    for p in D["paired"]:
        W(S2)
        W(f"  {p['title']}   [{p['a']} -> {p['b']}]  n={p['n_paired']}")
        W(S2)
        W(f"    Both correct={p['both_correct']}  Both wrong={p['both_wrong']}  "
          f"Regresi={p['regression']}  Perbaikan={p['improvement']}  Net={p['net_gain']:+d}")
        sig = "SIGNIFIKAN" if p["mcnemar_p"] < 0.05 else "TIDAK signifikan"
        W(f"    McNemar exact p = {p['mcnemar_p']:.4f}  -> {sig} (alpha=0.05)")
        W(f"    Regresi per difficulty  : {p['regression_by_difficulty'] or '-'}")
        W(f"    Perbaikan per difficulty: {p['improvement_by_difficulty'] or '-'}")
        W(f"    Primary error pada regresi        : {p['regression_primary_errors'] or '-'}")
        W(f"    Primary error yang diperbaiki     : {p['improvement_fixed_errors'] or '-'}")
        for tag, dg in (("regresi", p["diag_regression"]), ("perbaikan", p["diag_improvement"])):
            extra = []
            if dg["mean_recall"] is not None:
                extra.append(f"mean recall={N(dg['mean_recall'])}")
            if dg["mean_steps"] is not None:
                extra.append(f"mean steps={N(dg['mean_steps'], 2)}")
                extra.append(f"decomp fail={P(dg['decomp_fail_rate'])}")
            if extra:
                W(f"    Diagnostik {tag:<9}: " + ", ".join(extra))
        for tag, cases in (("REGRESI", p["cases_regression"]), ("PERBAIKAN", p["cases_improvement"])):
            for c in cases:
                W()
                W(f"    [{tag}] Test ID {c['test_id']} ({c['difficulty']})")
                W(f"      Q      : {c['nl_query']}")
                W(f"      Gold   : {c['gold_sql']}")
                W(f"      Pred A : {c['pred_a']}")
                W(f"      Pred B : {c['pred_b']}")
                W(f"      Err A={c['error_types_a']}  Err B={c['error_types_b']}")
                W(f"      Recall B={c['recall_b']:.2f}  missing ids B={c['missing_ids_b']}  "
                  f"steps B={c['n_steps_b']}  decomp_ok B={c['decomp_ok_b']}")
        W()

    # ---- 14
    h = D["hard"]
    head(f"SECTION 14 — Hard Cases: Konsistensi Tipe Error ({h['n']} kueri)")
    W(f"  Per difficulty                : {h['by_difficulty']}")
    W(f"  Primary error identik di semua mode : {h['consistent_primary_error_n']}/{h['n']}  "
      f"{h['consistent_primary_error_dist']}")
    W(f"  Primary error (mode terakhir) : {h['primary_error_dist_last_mode']}")
    W(f"  Mean klausa gold  hard={N(h['mean_clauses_hard'], 2)}  semua={N(h['mean_clauses_all'], 2)}")
    W(f"  Porsi JOIN        hard={P(h['join_share_hard'])}  semua={P(h['join_share_all'])}")
    W()
    for e in h["examples"]:
        W(f"  Test ID {e['test_id']} ({e['difficulty']})  primary per mode: {e['primary_by_mode']}")
        W(f"    Q    : {e['nl_query']}")
        W(f"    Gold : {e['gold_sql']}")
        W(f"    Pred : {e['pred_sql_last_mode']}")
        W()

    # ---- 15
    head("SECTION 15 — Latensi per Mode (detik)")
    W(f"  {'Mode':<14} {'total':>9} {'splade':>9} {'reason':>9} {'sqlgen':>9} {'tot.OK':>9} {'tot.gagal':>10}")
    for m in modes:
        v = D["latency"][m]
        W(f"  {m:<14} {N(v['mean_total'], 1):>9} {N(v['mean_splade'], 1):>9} "
          f"{N(v['mean_reasoning'], 1):>9} {N(v['mean_sqlgen'], 1):>9} "
          f"{N(v['mean_total_success'], 1):>9} {N(v['mean_total_failed'], 1):>10}")
    W()


def write_paired_csv(path: Path, all_recs: Dict[str, List[QRecord]]) -> None:
    modes = [m for m in MODE_ORDER if m in all_recs]
    by_id = {m: {r.test_id: r for r in all_recs[m]} for m in modes}
    ids = sorted(set.union(*[set(by_id[m]) for m in modes])) if modes else []
    fields = ["test_id", "difficulty_type", "nl_query", "gold_sql", "pattern"]
    for m in modes:
        fields += [f"{m}_ok", f"{m}_primary_error", f"{m}_pred_sql"]
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for tid in ids:
            present = [m for m in modes if tid in by_id[m]]
            first = by_id[present[0]][tid]
            oks = [by_id[m][tid].execution_match for m in present]
            pat = ("all_correct" if all(oks) else "all_wrong" if not any(oks) else "mixed")
            row: Dict[str, Any] = {"test_id": tid, "difficulty_type": first.difficulty_type,
                                   "nl_query": first.nl_query, "gold_sql": first.gold_sql,
                                   "pattern": pat}
            for m in present:
                r = by_id[m][tid]
                row[f"{m}_ok"] = r.execution_match
                row[f"{m}_primary_error"] = "" if r.execution_match else primary_error(r)
                row[f"{m}_pred_sql"] = r.pred_sql
            w.writerow(row)


def write_report(
    fh,
    mode_ana: Dict[str, Dict],
    cross:    Dict[str, Any],
    all_recs: Dict[str, List[QRecord]],
    ts:       str,
    deep:     Optional[Dict[str, Any]] = None,
) -> None:
    modes = [m for m in MODE_ORDER if m in mode_ana]

    def W(s: str = "") -> None:
        fh.write(s + "\n")

    W(S1)
    W("  LAPORAN ANALISIS KESALAHAN (ERROR TAXONOMY & DEEP DIAGNOSTICS)")
    W("  Penelitian: Text-to-SQL | SPLADE + Query Decomposition + Llama-3 LoRA")
    W(S1)
    W(f"  Dibuat : {ts}")
    W(f"  Mode   : {', '.join(MODE_SHORT.get(m, m) for m in modes)}")
    W(S1)
    W()
    W("  DAFTAR ISI")
    W("    [0]  Ringkasan Eksekutif (Matriks Error 4 Mode — Sumber Gambar 6)")
    W("    [1]  Distribusi Kesalahan per Mode & Tingkat Kesulitan")
    W("    [2]  Analisis Query Decomposition (QD)")
    W("    [3]  Analisis SPLADE Schema Retrieval")
    W("    [4]  Analisis Lintas Mode (Hard/Easy Cases & Win Matrix)")
    W("    [5]  Analisis Komponen SQL (Component F1 per Klausa)")
    W("    [6]  Contoh Kueri Representatif per Kategori Kesalahan")
    W("    [7]  Hard Cases Detail (Gagal di Semua Mode)")
    W("    [8-15] Analisis Mendalam (Wilson CI, Primary Error, Kompleksitas,")
    W("           SPLADE/QD Mendalam, Efek Berpasangan McNemar, & Latensi)")
    W()

    def _box(headers: List[str], rows_d: List[List[Any]], aligns: Optional[List[str]] = None) -> None:
        srows = [[str(c) for c in r] for r in rows_d]
        ws = [len(str(h)) for h in headers]
        for r in srows:
            for i, c in enumerate(r):
                ws[i] = max(ws[i], len(c))
        if aligns is None:
            aligns = ["<"] + [">"] * (len(headers) - 1)
        hl = "  +" + "+".join("-" * (w + 2) for w in ws) + "+"
        def _fr(cs):
            return "  |" + "|".join(f" {c:{aligns[i]}{ws[i]}} " for i, c in enumerate(cs)) + "|"
        W(hl); W(_fr(headers)); W(hl)
        for r in srows:
            W(_fr(r))
        W(hl)

    # ── Section 0: Executive Summary ───────────────────────────────────────
    W(S1)
    W("  SECTION 0 — Ringkasan Eksekutif (Matriks Kesalahan Lintas Konfigurasi)")
    W(S1)
    W()
    W("  A. Ringkasan Status Eksekusi (N = 100 per konfigurasi)")
    ov_rows = []
    for m in modes:
        ana = mode_ana[m]
        ec = ana.get("error_counts", {})
        n_crash = ec.get(ET.EXEC_CRASH, 0)
        n_rm = ec.get(ET.RESULT_MISMATCH, 0)
        exec_ok_n = ana["n_total"] - n_crash
        ov_rows.append([
            MODE_SHORT.get(m, m),
            f"{ana['n_success']}%",
            f"{exec_ok_n}%",
            ana["n_failed"],
            n_crash,
            n_rm,
        ])
    _box(["Konfigurasi", "EX Benar", "Executability", "Total Gagal", "Exec Crash", "Result Mismatch"], ov_rows)
    W("  Catatan: Total Gagal = Exec Crash + Result Mismatch; Executability = 100% - Exec Crash.")
    W()

    W("  B. Matriks Kategori Kesalahan Multi-Label (Sumber Gambar 6)")
    err_order = [
        (ET.EXEC_CRASH, "Execution Crash"),
        (ET.RESULT_MISMATCH, "Result Mismatch"),
        (ET.WRONG_SELECT, "Wrong SELECT"),
        (ET.WRONG_WHERE, "Wrong WHERE"),
        (ET.WRONG_ORDER, "Wrong ORDER BY"),
        (ET.WRONG_GROUP, "Wrong GROUP BY"),
        (ET.DECOMP_FAIL, "Decomposition Failure"),
        (ET.MISSING_JOIN, "Missing JOIN"),
        (ET.WRONG_LIMIT, "Wrong LIMIT"),
        (ET.WRONG_JOIN, "Wrong JOIN"),
        (ET.WRONG_TABLE, "Wrong TABLE"),
    ]
    mat_rows = []
    for ek, elab in err_order:
        vals = [mode_ana[m].get("error_counts", {}).get(ek, 0) for m in modes]
        if any(vals):
            mat_rows.append([elab] + vals + [sum(vals)])
    _box(["Kategori Kesalahan"] + [MODE_SHORT.get(m, m) for m in modes] + ["Total"], mat_rows)
    W()

    # ── Section 1 ──────────────────────────────────────────────────────────
    W(S1)
    W("  SECTION 1 — Ringkasan Kinerja & Distribusi Kesalahan per Mode")
    W(S1)
    W()
    for m in modes:
        ana = mode_ana[m]
        W(S2)
        W(f"  {MODE_LABEL.get(m, m).upper()}")
        W(S2)
        W(f"  Total query   : {ana['n_total']}")
        W(f"  Berhasil (EX) : {ana['n_success']}  ({_pct(ana['ex_rate'])})")
        W(f"  Gagal         : {ana['n_failed']}  ({_pct(1 - ana['ex_rate'])})")
        W()
        W("  Distribusi Tipe Kesalahan (multi-label: satu kueri dapat memiliki >1 kategori):")
        for etype, cnt in sorted(ana.get("error_counts", {}).items(), key=lambda x: -x[1]):
            pct_v = cnt / ana["n_failed"] * 100 if ana["n_failed"] else 0
            W(f"    [{cnt:3d} / {pct_v:5.1f}%]  {etype:<25}  {ERR_DESC.get(etype, etype)}")
        W()
        W("  Per Tingkat Kesulitan:")
        for diff, d in ana.get("by_difficulty", {}).items():
            W(f"    [{diff}]  n={d['n']}  Berhasil={d['n_success']}  "
              f"EX={_pct(d['ex_rate'])}  Gagal={d['n_failed']}")
            top_err = list(d["error_counts"].items())[:3]
            if top_err:
                W(f"           Top errors: " +
                  ", ".join(f"{e}({c})" for e, c in top_err))
        W()

    # ── Section 2: CoT ─────────────────────────────────────────────────────
    W(S1)
    W("  SECTION 2 — Analisis CoT Query Decomposition")
    W(S1)
    W()
    for m in ["only_qd", "qd_splade"]:
        if m not in mode_ana:
            continue
        cot = mode_ana[m].get("cot_stats")
        if not cot:
            continue
        W(f"  {MODE_LABEL.get(m, m)}")
        W(f"  Dekomposisi BERHASIL (decomp_parse_ok=True) :")
        W(f"    Kueri    : {cot['decomp_ok_n']}")
        W(f"    EX Rate  : {_pct(cot['decomp_ok_rate'])}  ({cot['decomp_ok_ex']}/{cot['decomp_ok_n']})")
        W(f"  Dekomposisi GAGAL (decomp_parse_ok=False) — fallback steps=[] :")
        W(f"    Kueri    : {cot['decomp_fail_n']}")
        W(f"    EX Rate  : {_pct(cot['decomp_fail_rate'])}  ({cot['decomp_fail_ex']}/{cot['decomp_fail_n']})")
        W()
        W(f"  Pengaruh Jumlah Langkah (n_steps):")
        W(f"    {'Langkah':<15} {'Kueri':>6}  {'Berhasil':>9}  {'EX Rate':>9}")
        W(f"    {'-'*45}")
        for ns, sd in sorted(cot.get("by_n_steps", {}).items()):
            lbl = f"{ns} langkah" if ns > 0 else "0 (gagal/none)"
            W(f"    {lbl:<15} {sd['n']:>6}  {sd['success']:>9}  {_pct(sd['rate']):>9}")
        W()

    # ── Section 3: SPLADE ──────────────────────────────────────────────────
    W(S1)
    W("  SECTION 3 — Analisis SPLADE Schema Retrieval")
    W(S1)
    W()
    for m in ["only_splade", "qd_splade"]:
        if m not in mode_ana:
            continue
        sp = mode_ana[m].get("splade_stats")
        if not sp:
            continue
        W(f"  {MODE_LABEL.get(m, m)}")
        W(f"  Rata-rata Column Recall : {sp['avg_recall']:.4f}")
        W(f"  High Recall (>= 0.8)    : {sp['high_recall_n']} kueri  "
          f"EX = {_pct(sp['high_recall_rate'])}  ({sp['high_recall_ex']}/{sp['high_recall_n']})")
        W(f"  Low Recall  (<  0.8)    : {sp['low_recall_n']} kueri  "
          f"EX = {_pct(sp['low_recall_rate'])}  ({sp['low_recall_ex']}/{sp['low_recall_n']})")
        W(f"  Insight: Recall SPLADE yang lebih tinggi {'berkorelasi positif' if sp['high_recall_rate'] >= sp['low_recall_rate'] else 'tidak selalu berkorelasi'} dengan EX.")
        W()

    # ── Section 4: Cross-mode ──────────────────────────────────────────────
    W(S1)
    W("  SECTION 4 — Analisis Lintas Mode (Cross-Mode Analysis)")
    W(S1)
    W()
    W(f"  Hard Cases (gagal di SEMUA mode) : {len(cross['hard_cases'])} kueri")
    if cross["hard_cases"]:
        W(f"  IDs : {cross['hard_cases']}")
    W()
    W(f"  Easy Cases (berhasil di SEMUA mode) : {len(cross['easy_cases'])} kueri")
    if cross["easy_cases"]:
        W(f"  IDs : {cross['easy_cases']}")
    W()
    W("  Kegagalan Eksklusif per Mode (hanya mode ini yang gagal):")
    for m in modes:
        ids = cross["mode_only_fail"].get(m, [])
        W(f"    {MODE_LABEL.get(m, m)[:40]:<42}: {len(ids)} kueri  {ids[:8]}")
    W()
    W("  Keberhasilan Eksklusif per Mode (hanya mode ini yang berhasil):")
    for m in modes:
        ids = cross["mode_only_ok"].get(m, [])
        W(f"    {MODE_LABEL.get(m, m)[:40]:<42}: {len(ids)} kueri  {ids[:8]}")
    W()
    W("  Win Matrix (baris menang atas kolom):")
    hdr = f"  {'':28}" + "".join(f"  {m[:10]:>10}" for m in modes)
    W(hdr)
    for m1 in modes:
        row = f"  {MODE_LABEL.get(m1, m1)[:26]:<28}"
        for m2 in modes:
            v = "—" if m1 == m2 else str(cross["win_matrix"][m1][m2])
            row += f"  {v:>10}"
        W(row)
    W()
    W("  Peningkatan/Regresi vs Baseline:")
    W(f"  {'Mode':<44} {'Regress':>8} {'Improve':>8} {'Both OK':>8} {'Both X':>8}")
    W(f"  {'-'*80}")
    for m, imp in cross.get("improvement_vs_baseline", {}).items():
        lbl = MODE_LABEL.get(m, m)[:42]
        W(f"  {lbl:<44} {imp['regression']:>8} {imp['improvement']:>8} "
          f"{imp['both_correct']:>8} {imp['both_wrong']:>8}")
    W()

    # ── Section 5: Component F1 ────────────────────────────────────────────
    W(S1)
    W("  SECTION 5 — Analisis Komponen SQL (Component F1)")
    W(S1)
    W()
    cfields  = ["table_f1", "sel_f1", "joinon_f1", "where_f1", "group_f1", "order_f1", "limit_f1"]
    clabels  = ["TABLE",    "SELECT", "JOIN ON",    "WHERE",    "GROUP BY", "ORDER BY", "LIMIT"]
    diff_ord = ["Easy", "Medium", "Hard", "Extra (Nested Query)"]

    def component_is_relevant(r: QRecord, field_name: str) -> bool:
        # Selaras dengan evaluator: komponen yang tidak muncul pada gold maupun
        # prediksi tidak dimasukkan ke rata-rata F1 komponen.
        if field_name in ("table_f1", "sel_f1"):
            return True
        if field_name == "joinon_f1":
            return _has_join(r.gold_sql) or _has_join(r.pred_sql)
        if field_name == "where_f1":
            return _has_where(r.gold_sql) or _has_where(r.pred_sql)
        if field_name == "group_f1":
            return _has_group(r.gold_sql) or _has_group(r.pred_sql)
        if field_name == "order_f1":
            return _has_order(r.gold_sql) or _has_order(r.pred_sql)
        if field_name == "limit_f1":
            return _has_limit(r.gold_sql) or _has_limit(r.pred_sql)
        return True

    def component_avg(records: List[QRecord], field_name: str) -> Optional[float]:
        relevant = [r for r in records if component_is_relevant(r, field_name)]
        return sum(getattr(r, field_name) for r in relevant) / len(relevant) if relevant else None

    for m in modes:
        recs_m = all_recs.get(m, [])
        if not recs_m:
            continue
        W(f"  {MODE_LABEL.get(m, m)}")
        W(f"  {'Komponen':<12} {'Overall':>8}" +
          "".join(f"  {d[:6]:>8}" for d in ["Easy", "Medium", "Hard", "Extra"]))
        W(f"  {'-'*68}")
        for cf, cl in zip(cfields, clabels):
            ov = component_avg(recs_m, cf)
            row = f"  {cl:<12} {ov:>8.3f}" if ov is not None else f"  {cl:<12} {'N/A':>8}"
            for diff in diff_ord:
                sub = [r for r in recs_m if r.difficulty_type == diff]
                avg = component_avg(sub, cf)
                row += f"  {avg:>8.3f}" if avg is not None else f"  {'N/A':>8}"
            W(row)
        W()

    # ── Section 6: Examples ────────────────────────────────────────────────
    W(S1)
    W("  SECTION 6 — Contoh Query Representatif per Kategori Kesalahan")
    W(S1)
    W()
    shown: Set[str] = set()
    for m in modes:
        for etype, exs in mode_ana[m].get("examples", {}).items():
            if etype in shown:
                continue
            shown.add(etype)
            W(S2)
            W(f"  [{etype}]  {ERR_DESC.get(etype, etype)}")
            W(f"  (Mode: {MODE_LABEL.get(m, m)})")
            W(S2)
            for i, ex in enumerate(exs[:2], 1):
                W(f"  Contoh {i} — Test ID {ex['test_id']} ({ex['difficulty']})")
                W(f"    Pertanyaan  : {ex['nl_query']}")
                W(f"    Gold SQL    : {ex['gold_sql']}")
                W(f"    Pred SQL    : {ex['pred_sql']}")
                W(f"    Pred Exec   : {ex['exec_pred']}  | SPLADE Recall : {ex['splade_recall']:.3f}")
                W(f"    Decomp OK   : {ex['decomp_ok']}  | N Steps        : {ex['n_steps']}")
                W()

    # ── Section 7: Hard Cases ──────────────────────────────────────────────
    W(S1)
    W(f"  SECTION 7 — Hard Cases Detail ({len(cross['hard_cases'])} kueri gagal di semua mode)")
    W(S1)
    W()
    hard_set = set(cross["hard_cases"])
    base_recs = all_recs.get(modes[0] if modes else "baseline", [])
    hard_recs = sorted([r for r in base_recs if r.test_id in hard_set], key=lambda x: x.test_id)
    if hard_recs:
        W(f"  {'ID':>4}  {'Difficulty':<24}  Pertanyaan")
        W(f"  {'-'*72}")
        for r in hard_recs:
            nl = r.nl_query[:50] + "..." if len(r.nl_query) > 50 else r.nl_query
            W(f"  {r.test_id:>4}  {r.difficulty_type:<24}  {nl}")
        W()
        W("  Analisis Detail Hard Cases (5 pertama):")
        for r in hard_recs[:5]:
            W(S2)
            W(f"  Test ID {r.test_id} ({r.difficulty_type})")
            W(f"  Pertanyaan : {r.nl_query}")
            W(f"  Gold SQL   : {r.gold_sql}")
            W()
    else:
        W("  (Tidak ada data hard cases tersedia)")
    W()
    if deep:
        write_deep_report(fh, deep)
    W(S1)
    W("  AKHIR LAPORAN")
    W(S1)

# =============================================================================
# CSV export
# =============================================================================
def write_csv(
    path: Path,
    mode_ana: Dict[str, Dict],
    modes:    List[str],
) -> None:
    FIELDS = [
        "test_id", "mode", "difficulty_type", "nl_query",
        "gold_sql", "pred_sql",
        "execution_match", "pred_exec_ok", "gold_exec_ok",
        "error_types", "decomp_parse_ok", "n_steps",
        "splade_recall", "schema_violation_count", "schema_violation_types",
        "table_f1", "sel_f1", "joinon_f1", "where_f1",
        "group_f1", "order_f1", "limit_f1", "total_latency_s",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for m in modes:
            for r in mode_ana.get(m, {}).get("_failed_recs", []):
                w.writerow({
                    "test_id":                r.test_id,
                    "mode":                   r.mode,
                    "difficulty_type":        r.difficulty_type,
                    "nl_query":               r.nl_query,
                    "gold_sql":               r.gold_sql,
                    "pred_sql":               r.pred_sql,
                    "execution_match":        r.execution_match,
                    "pred_exec_ok":           r.pred_sql_exec_ok,
                    "gold_exec_ok":           r.gold_sql_exec_ok,
                    "error_types":            "|".join(r.error_types),
                    "decomp_parse_ok":        r.decomp_parse_ok,
                    "n_steps":                r.n_steps,
                    "splade_recall":          r.splade_recall,
                    "schema_violation_count": r.schema_violation_count,
                    "schema_violation_types": r.schema_violation_types,
                    "table_f1":               r.table_f1,
                    "sel_f1":                 r.sel_f1,
                    "joinon_f1":              r.joinon_f1,
                    "where_f1":               r.where_f1,
                    "group_f1":               r.group_f1,
                    "order_f1":               r.order_f1,
                    "limit_f1":               r.limit_f1,
                    "total_latency_s":        r.total_latency_s,
                })

# =============================================================================
# Main
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Error Analysis — Text-to-SQL SPLADE+CoT+Llama3")
    parser.add_argument("--mode", choices=MODE_ORDER, default=None,
                        help="Analisis satu mode. Default: semua mode.")
    parser.add_argument("--out", type=str, default=str(OUT_DIR),
                        help="Direktori output analisis kesalahan.")
    parser.add_argument(
        "--eval-results-dir", type=str, default=str(EVAL_DIR / "results"),
        help="Direktori output evaluasi_q1.py yang berisi CSV detail komponen.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = [args.mode] if args.mode else MODE_ORDER

    print("[INFO] Memuat data JSONL...")
    all_recs: Dict[str, List[QRecord]] = {}
    for m in target:
        try:
            recs = load_jsonl(m)
        except ValueError as e:
            print(f"[ERROR] {e}")
            return 1
        if recs:
            print(f"  {m}: {len(recs)} records")
            all_recs[m] = recs
        else:
            print(f"  {m}: tidak ditemukan — dilewati")

    if not all_recs:
        print("[ERROR] Tidak ada data. Periksa path Q1_RESULTS.")
        return 1

    print("[INFO] Memperkaya data dengan component F1 dari CSV...")
    n_matched, n_missing = enrich_f1(all_recs, Path(args.eval_results_dir))
    if n_missing:
        print(
            "[ERROR] Analisis dihentikan agar kategori kesalahan berbasis F1 tidak "
            "dihitung dari nilai default nol. Jalankan evaluasi_q1.py terlebih dahulu "
            "dan pastikan --eval-results-dir menunjuk ke folder hasil yang benar."
        )
        return 1
    print(f"[INFO] Component F1 berhasil dicocokkan untuk {n_matched} record.")

    print("[INFO] Menganalisis setiap mode...")
    mode_ana: Dict[str, Dict] = {}
    for m, recs in all_recs.items():
        print(f"  -> {m}")
        mode_ana[m] = analyze_mode(recs)

    print("[INFO] Analisis lintas mode...")
    cross = cross_analysis(mode_ana, all_recs)
    print("[INFO] Analisis mendalam (SPLADE, QD, paired, hard cases)...")
    deep = deep_analysis(all_recs)

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    txt_path  = out_dir / "error_taxonomy_report.txt"
    csv_path  = out_dir / "error_per_failed_query.csv"
    json_path = out_dir / "error_taxonomy_summary.json"

    print(f"[INFO] Menulis laporan teks  -> {txt_path}")
    with open(txt_path, "w", encoding="utf-8") as fh:
        write_report(fh, mode_ana, cross, all_recs, ts, deep)

    paired_path = out_dir / "error_paired_comparison.csv"
    print(f"[INFO] Menulis CSV paired    -> {paired_path}")
    write_paired_csv(paired_path, all_recs)

    print(f"[INFO] Menulis CSV detail    -> {csv_path}")
    write_csv(csv_path, mode_ana, list(all_recs.keys()))

    print(f"[INFO] Menulis JSON summary  -> {json_path}")
    json_out = {
        "generated_at":    ts,
        "modes_analyzed":  list(all_recs.keys()),
        "by_mode":         {m: {k: v for k, v in ana.items() if k != "_failed_recs"}
                            for m, ana in mode_ana.items()},
        "cross_mode":      cross,
        "deep_analysis":   deep,
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_out, fh, ensure_ascii=False, indent=2, default=str)

    # Console summary
    print()
    print(S1)
    print("  RINGKASAN HASIL ERROR ANALYSIS")
    print(S1)
    modes_ok = list(all_recs.keys())
    hdr = f"  {'Metric':<30}" + "".join(f"  {m[:12]:>12}" for m in modes_ok)
    print(hdr)
    print(f"  {'-'*68}")
    for label, key in [
        ("Total Kueri",    "n_total"),
        ("Berhasil (EX)",  "n_success"),
        ("Gagal",          "n_failed"),
        ("EX Rate",        "ex_rate"),
    ]:
        vals = []
        for m in modes_ok:
            v = mode_ana.get(m, {}).get(key, 0)
            vals.append(f"{v*100:.1f}%" if key == "ex_rate" else str(v))
        print(f"  {label:<30}" + "".join(f"  {v:>12}" for v in vals))
    print()
    print(f"  Hard Cases : {len(cross['hard_cases'])} kueri (gagal di semua mode)")
    print(f"  Easy Cases : {len(cross['easy_cases'])} kueri (berhasil di semua mode)")
    print()
    print(f"  Output:")
    print(f"    TXT  : {txt_path}")
    print(f"    CSV  : {csv_path}")
    print(f"    JSON : {json_path}")
    print(S1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
