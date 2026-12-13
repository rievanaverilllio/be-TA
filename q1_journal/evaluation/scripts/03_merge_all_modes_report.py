# -*- coding: utf-8 -*-
"""
merge_all_modes.py
------------------
Menggabungkan laporan evaluasi tiap mode menjadi satu file txt all-modes.

Membaca:
  - results/{mode}/evaluasi_q1_summary_{mode}.json  (data metrik)
  - results/{mode}/evaluasi_q1_{mode}.txt            (laporan per mode)

Menulis:
  - results/evaluasi_q1_all_modes.txt               (laporan gabungan)

Usage:
  python merge_all_modes.py
  python merge_all_modes.py --modes qd_splade only_qd  # subset mode
  python merge_all_modes.py --out my_report.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Paths
# =============================================================================
SCRIPT_DIR  = Path(__file__).resolve().parent
BASE_DIR    = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("script", "scripts") else SCRIPT_DIR
RESULTS_DIR = BASE_DIR / "results"
BY_MODE_DIR = RESULTS_DIR / "05_by_mode"
ALL_MODES   = ["baseline", "only_splade", "only_qd", "qd_splade"]

MODE_LABEL = {
    "baseline":    "Baseline (Full Schema, No QD)",
    "only_splade": "SPLADE (Schema Filtered, No QD)",
    "only_qd":     "QD (Full Schema + QD)",
    "qd_splade":   "QD + SPLADE (Full Pipeline)",
}

DIFFICULTIES = ["Easy", "Medium", "Hard", "Extra (Nested Query)"]
CLAUSES      = ["TABLE", "SEL", "JOINON", "WHERE", "GROUP", "ORDER", "LIMIT"]

# =============================================================================
# Helpers
# =============================================================================

def _load_json(mode: str) -> Optional[Dict[str, Any]]:
    path = BY_MODE_DIR / mode / "summary.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  [WARN] Gagal membaca {path.name}: {e}")
        return None


def _overall(data: Dict, mode: str) -> Optional[Dict]:
    return data.get("by_mode", {}).get(mode, {}).get("overall")


def _by_diff(data: Dict, mode: str, diff: str) -> Optional[Dict]:
    return data.get("by_mode", {}).get(mode, {}).get("by_difficulty", {}).get(diff)


def _pct(v: Optional[float]) -> str:
    if v is None:
        return "  N/A   "
    return f"{v * 100:6.2f}%"


def _f4(v: Optional[float]) -> str:
    if v is None:
        return "  N/A  "
    return f"{v:.4f}"


def _f1(v: Optional[float]) -> str:
    if v is None:
        return "   N/A   "
    return f"{v:.4f}"


def _col(text: str, width: int = 18) -> str:
    return str(text).ljust(width)


def _hr(char: str = "=", width: int = 70) -> str:
    return char * width


def _section(n: str, title: str) -> str:
    return (
        "\n" + _hr("=") + "\n"
        f"  SECTION {n} — {title}\n"
        + _hr("=")
    )


def _mode_header(mode: str) -> str:
    label = MODE_LABEL.get(mode, mode.upper())
    return "\n" + _hr("-") + f"\n  Mode: {mode.upper()}  ({label})\n" + _hr("-")


def _section6_latency(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Latency Breakdown (SPLADE vs CoT vs SQL Gen)."""
    lines = [_section("6", "Computational Efficiency (Latency Breakdown)")]
    col_w = 20
    
    for diff in DIFFICULTIES:
        lines.append(f"\n  [{diff}]")
        header = _col("Phase", 28) + "".join(_col(m, col_w) for m in modes)
        lines.append("  " + header)
        lines.append("  " + "-" * (28 + col_w * len(modes)))
        metrics = [
            ("Retrieval (SPLADE)", "splade"),
            ("Reasoning (CoT)", "reasoning"),
            ("SQL Generation", "sql_gen_total"),
            ("Total Pipeline", "total_pipeline"),
        ]
        for label, key in metrics:
            row = _col(label, 28)
            for mode in modes:
                data = summaries.get(mode)
                bd = _by_diff(data, mode, diff) if data else None
                if not bd:
                    row += _col("N/A", col_w)
                    continue
                lat = bd.get("latency", {})
                if key == "total_pipeline":
                    v = bd.get("avg_runtime_s")
                    row += _col(f"{v:.2f} s" if v is not None else "N/A", col_w)
                elif key == "sql_gen_total":
                    v = lat.get("sql_gen_total")
                    row += _col(f"{v:.2f} s" if v is not None else "N/A", col_w)
                elif key == "splade":
                    if mode in ("only_qd", "baseline"):
                        row += _col("N/A", col_w)
                    else:
                        v = lat.get("splade")
                        row += _col(f"{v:.2f} s" if v is not None else "N/A", col_w)
                elif key == "reasoning":
                    if mode in ("only_splade", "baseline"):
                        row += _col("N/A", col_w)
                    else:
                        v = lat.get("reasoning")
                        row += _col(f"{v:.2f} s" if v is not None else "N/A", col_w)
                else:
                    v = lat.get(key)
                    row += _col(f"{v:.2f} s" if v is not None else "N/A", col_w)
            lines.append("  " + row)
    return "\n".join(lines)


def _section7_reasoning(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Pipeline Characteristics & Reasoning Quality."""
    lines = [_section("7", "Pipeline Characteristics & Reasoning Quality")]
    lines.append(
        "\n  Catatan Metrik:\n"
        "  - Database Execution Error Rate dievaluasi pada target live PostgreSQL database (db=llm_text_to_sql).\n"
        "    db.sql di repository berdialek MySQL; proses evaluasi menguji kecocokan eksekusi di PostgreSQL.\n"
        "  - Column Recall @K hanya relevan untuk mode berbasis SPLADE (qd_splade & only_splade). Mode lain berstatus N/A.\n"
        "  - Self-correction loop tidak aktif dalam arsitektur runtime pipeline saat ini (N/A).\n"
    )
    col_w = 20
    
    for diff in DIFFICULTIES:
        lines.append(f"\n  [{diff}]")
        header = _col("Metric", 36) + "".join(_col(m, col_w) for m in modes)
        lines.append("  " + header)
        lines.append("  " + "-" * (36 + col_w * len(modes)))
        metrics = [
            ("CoT Decomposition Parse Rate", "decomp_parse_rate"),
            ("Schema Invalidation Rate", "schema_invalid_rate"),
            ("Database Exec Error Rate (Postgres)", "db_error_rate"),
            ("Column Recall @K (SPLADE)", "col_recall"),
            ("Self-Correction Triggered", "self_correction_rate"),
        ]
        for label, key in metrics:
            row = _col(label, 36)
            for mode in modes:
                data = summaries.get(mode)
                bd = _by_diff(data, mode, diff) if data else None
                if not bd:
                    row += _col("N/A", col_w)
                    continue
                
                if key == "decomp_parse_rate":
                    if mode in ("only_splade", "baseline"):
                        row += _col("N/A", col_w)
                    else:
                        v = bd.get("decomp_parse_rate")
                        row += _col(f"{v*100:.2f}%" if v is not None else "N/A", col_w)
                elif key == "schema_invalid_rate":
                    sr = bd.get("schema_rate")
                    if sr is not None:
                        inv = (1.0 - sr) * 100.0
                        row += _col(f"{inv:.2f}%", col_w)
                    else:
                        row += _col("N/A", col_w)
                elif key == "db_error_rate":
                    n_diff = bd.get("n", 0)
                    errs = bd.get("ex_errors", 0)
                    if n_diff > 0:
                        er_rate = (errs / n_diff) * 100.0
                        row += _col(f"{er_rate:.2f}%", col_w)
                    else:
                        row += _col("N/A", col_w)
                elif key == "col_recall":
                    if mode in ("only_qd", "baseline"):
                        row += _col("N/A", col_w)
                    else:
                        v = bd.get("col_recall")
                        row += _col(f"{v*100:.2f}%" if v is not None else "N/A", col_w)
                elif key == "self_correction_rate":
                    row += _col("N/A", col_w)
                else:
                    row += _col("N/A", col_w)
            lines.append("  " + row)
    return "\n".join(lines)


# =============================================================================
# Sections
# =============================================================================

def _section1(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Aggregate Overview per Mode."""
    lines = [_section("1", "Aggregate Overview per Mode")]
    for mode in modes:
        data = summaries.get(mode)
        ov   = _overall(data, mode) if data else None
        lines.append(_mode_header(mode))
        if ov is None:
            lines.append("  [DATA TIDAK TERSEDIA]")
            continue
        n       = ov.get("n", 0)
        f1      = ov.get("micro_f1")
        prec    = ov.get("micro_precision")
        rec     = ov.get("micro_recall")
        tp      = ov.get("tp", 0)
        fp      = ov.get("fp", 0)
        fn      = ov.get("fn", 0)
        em_rate = ov.get("em_rate")
        em_hits = ov.get("em_hits", 0)
        ex_rate = ov.get("ex_rate")
        ex_hits = ov.get("ex_hits", 0)
        ex_tot  = ov.get("ex_total", n)
        schema  = ov.get("schema_rate")
        rt      = ov.get("avg_runtime_s")
        cf      = ov.get("component_f1", {})

        lines.append(f"  Total tests            : {n}")
        if rt is not None:
            lines.append(f"  Avg Inference Time (s) : {rt:.4f}")
        lines.append("")
        lines.append("  ── Exact Set Match ──")
        lines.append(f"    EM Rate   : {_pct(em_rate).strip()}  ({em_hits}/{n})")
        lines.append("")
        lines.append("  ── Execution Accuracy ──")
        lines.append(f"    EX Rate   : {_pct(ex_rate).strip()}  ({ex_hits}/{ex_tot})")
        lines.append("")
        lines.append("  ── Component Matching (Micro) ──")
        lines.append(f"    Precision : {_f4(prec)}")
        lines.append(f"    Recall    : {_f4(rec)}")
        lines.append(f"    F1        : {_f4(f1)}")
        lines.append(f"    TP={tp}, FP={fp}, FN={fn}")
        lines.append("")
        lines.append("  ── Component F1 per SQL Clause (Macro Avg) ──")
        cn = ov.get("component_n", {})
        cx = ov.get("component_exact", {})
        for cl in CLAUSES:
            v = cf.get(cl)
            n_val = cn.get(cl)
            x_val = cx.get(cl)
            if n_val is not None and n_val > 0 and x_val is not None and v is not None:
                lines.append(f"    {cl:<7} : {_f4(v)}  ({x_val}/{n_val})")
            elif n_val == 0:
                lines.append(f"    {cl:<7} : N/A")
            else:
                lines.append(f"    {cl:<7} : {_f4(v)}")
        lines.append("")
        lines.append("  ── Schema Validity ──")
        valid_cnt = round((schema or 0) * n)
        lines.append(f"    Rate   : {_f4(schema)}  ({valid_cnt}/{n} valid)")
    return "\n".join(lines)


def _section2(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Ablation Comparison Table."""
    lines = [_section("2", "Ablation Comparison Table (All Modes)")]
    # Header
    col_w = 18
    metrics = [
        ("EX Rate (Execution Accuracy)", "ex_rate", "pct"),
        ("EM Rate (Exact Set Match)",     "em_rate", "pct"),
        ("Component F1 (Micro)",         "micro_f1",        "f4"),
        ("Component Precision (Micro)",  "micro_precision", "f4"),
        ("Component Recall (Micro)",     "micro_recall",    "f4"),
        ("Schema Validity Rate",         "schema_rate",     "pct"),
        ("Avg Inference Time (s)",       "avg_runtime_s",   "raw"),
        ("TABLE F1 (Macro Avg)",         "TABLE",           "f4"),
        ("SEL F1 (Macro Avg)",           "SEL",             "f4"),
        ("JOINON F1 (Macro Avg)",        "JOINON",          "f4"),
        ("WHERE F1 (Macro Avg)",         "WHERE",           "f4"),
        ("GROUP F1 (Macro Avg)",         "GROUP",           "f4"),
        ("ORDER F1 (Macro Avg)",         "ORDER",           "f4"),
        ("LIMIT F1 (Macro Avg)",         "LIMIT",           "f4"),
    ]
    header = _col("Metric", 40) + "".join(_col(m, col_w) for m in modes)
    lines.append("\n" + header)
    lines.append("-" * (40 + col_w * len(modes)))
    for label, key, fmt in metrics:
        row = _col(label, 40)
        for mode in modes:
            data = summaries.get(mode)
            ov   = _overall(data, mode) if data else None
            if ov is None:
                row += _col("N/A", col_w)
                continue
            if key in CLAUSES:
                v = ov.get("component_f1", {}).get(key)
                cn = ov.get("component_n", {}).get(key)
                cx = ov.get("component_exact", {}).get(key)
                if v is not None and cn is not None and cn > 0 and cx is not None:
                    row += _col(f"{v:.4f} ({cx}/{cn})", col_w)
                elif cn == 0:
                    row += _col("N/A", col_w)
                else:
                    row += _col(f"{v:.4f}" if v is not None else "N/A", col_w)
            else:
                v = ov.get(key)
                if fmt == "pct":
                    row += _col(f"{(v or 0)*100:.2f}%", col_w)
                elif fmt == "f4":
                    row += _col(f"{v:.4f}" if v is not None else "N/A", col_w)
                else:
                    row += _col(f"{v:.3f}" if v is not None else "N/A", col_w)
        lines.append(row)
    return "\n".join(lines)


def _section3(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Per Difficulty Level."""
    lines = [_section("3", "Per Difficulty Level")]
    for mode in modes:
        data = summaries.get(mode)
        lines.append(_mode_header(mode))
        if data is None:
            lines.append("  [DATA TIDAK TERSEDIA]")
            continue
        for diff in DIFFICULTIES:
            bd = _by_diff(data, mode, diff)
            if bd is None:
                lines.append(f"\n  [{diff}]  (data tidak tersedia)")
                continue
            n      = bd.get("n", 0)
            f1     = bd.get("micro_f1")
            prec   = bd.get("micro_precision")
            rec    = bd.get("micro_recall")
            em_r   = bd.get("em_rate")
            em_h   = bd.get("em_hits", 0)
            ex_r   = bd.get("ex_rate")
            ex_h   = bd.get("ex_hits", 0)
            schema = bd.get("schema_rate")
            rt     = bd.get("avg_runtime_s")
            lines.append(f"\n  [{diff}]  n={n}")
            lines.append(f"    Component F1  : {_f4(f1)}  (P={_f4(prec)}, R={_f4(rec)})")
            lines.append(f"    EM Rate       : {_pct(em_r).strip()}  ({em_h}/{n})")
            lines.append(f"    EX Rate       : {_pct(ex_r).strip()}  ({ex_h}/{n})")
            lines.append(f"    Schema Valid  : {_pct(schema).strip()}")
            if rt is not None:
                lines.append(f"    Avg Time      : {rt:.3f}s")
    return "\n".join(lines)


def _section4_comparison(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Cross-mode difficulty comparison table."""
    lines = [_section("4", "Cross-Mode Difficulty Comparison (EX Rate & F1)")]
    col_w = 22
    for metric_name, metric_key, fmt in [
        ("EX Rate (%)", "ex_rate", "pct"),
        ("EM Rate (%)", "em_rate", "pct"),
        ("Component F1", "micro_f1", "f4"),
        ("Schema Valid (%)", "schema_rate", "pct"),
    ]:
        lines.append(f"\n  [{metric_name}]")
        header = _col("Difficulty", 28) + "".join(_col(m, col_w) for m in modes)
        lines.append("  " + header)
        lines.append("  " + "-" * (28 + col_w * len(modes)))
        for diff in DIFFICULTIES:
            row = _col(diff, 28)
            for mode in modes:
                data = summaries.get(mode)
                bd   = _by_diff(data, mode, diff) if data else None
                v    = bd.get(metric_key) if bd else None
                if fmt == "pct":
                    row += _col(f"{(v or 0)*100:.2f}%" if v is not None else "N/A", col_w)
                else:
                    row += _col(f"{v:.4f}" if v is not None else "N/A", col_w)
            lines.append("  " + row)
    return "\n".join(lines)


def _section5(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Component F1 per SQL Clause × Difficulty × Mode."""
    lines = [_section("5", "Component F1 per SQL Clause × Difficulty × Mode")]
    lines.append(
        "\n  Keterangan Format Angka:\n"
        "  - Format: <Macro F1> (<exact_matches>/<total_evaluated>)\n"
        "    * <Macro F1> = Rata-rata F1-score komponen klausa pada kategori tersebut.\n"
        "    * <exact_matches> = Jumlah query dengan kecocokan klausa persis 100% (F1 = 1.0).\n"
        "    * <total_evaluated> = Jumlah query yang dievaluasi (memiliki klausa di Gold SQL atau di Pred SQL).\n"
        "  - Tanda 'N/A' ditampilkan jika klausa tersebut tidak hadir sama sekali pada subset query terkait\n"
        "    (misalnya klausa GROUP pada kategori Easy di mana n_gold=0 dan n_pred=0; bukan berarti model gagal).\n"
        "  - Catatan Khusus Klausa WHERE pada Kategori Hard:\n"
        "    Seluruh 25 query ground truth kategori Hard (test ID 51-75) bertipe agregasi (GROUP BY + HAVING)\n"
        "    dan memiliki 0 klausa WHERE di Gold SQL. Nilai penyebut n=3..7 dengan F1 0.0000 murni merupakan\n"
        "    False Positive (model halusinasi klausa WHERE atau salah menempatkan kondisi HAVING ke WHERE).\n"
        "    Oleh karena itu, nilai F1=0.0000 ini tidak merepresentasikan kegagalan filtering dan tidak dijadikan dasar kesimpulan.\n"
    )
    col_w = 20
    for cl in CLAUSES:
        lines.append(f"\n  [{cl}]")
        header = _col("Difficulty", 28) + "".join(_col(m, col_w) for m in modes)
        lines.append("  " + header)
        lines.append("  " + "-" * (28 + col_w * len(modes)))
        for diff in DIFFICULTIES:
            row = _col(diff, 28)
            for mode in modes:
                data = summaries.get(mode)
                bd   = _by_diff(data, mode, diff) if data else None
                cf   = bd.get("component_f1", {}) if bd else {}
                cn   = bd.get("component_n", {}) if bd else {}
                cx   = bd.get("component_exact", {}) if bd else {}
                v    = cf.get(cl)
                n_val = cn.get(cl)
                x_val = cx.get(cl)
                if n_val is not None and n_val > 0 and x_val is not None and v is not None:
                    row += _col(f"{v:.4f} ({x_val}/{n_val})", col_w)
                elif n_val == 0:
                    row += _col("N/A", col_w)
                else:
                    row += _col(f"{v:.4f}" if v is not None else "N/A", col_w)
            lines.append("  " + row)
    return "\n".join(lines)


def _extract_section(txt: str, section_number: str) -> str:
    """Extract a section block from a .txt report by SECTION number.
    Returns content lines AFTER the opening === header and === underline,
    up to (but not including) the next ===... header.
    """
    # Find the line containing SECTION N
    marker = f"SECTION {section_number} "
    lines  = txt.splitlines()
    start  = -1
    for i, line in enumerate(lines):
        if marker in line:
            # Skip the two === lines surrounding the header
            # lines[i-1] is the === above, lines[i+1] is the === below
            start = i + 2  # content starts after closing ===
            break
    if start == -1:
        return ""
    # Collect until the next === block
    content: List[str] = []
    for line in lines[start:]:
        if line.startswith("======"):
            break
        content.append(line)
    # Strip trailing blank lines
    while content and not content[-1].strip():
        content.pop()
    return "\n".join(content)


def _load_section_from_txt(mode: str, section_number: str) -> str:
    """Load a specific section from a mode's .txt report by section number."""
    path = BY_MODE_DIR / mode / "report.txt"
    if not path.exists():
        return f"  [FILE TIDAK DITEMUKAN: {path.name}]"
    txt   = path.read_text(encoding="utf-8")
    block = _extract_section(txt, section_number)
    if not block:
        return f"  [SECTION {section_number} TIDAK DITEMUKAN]"
    return block


def _section8_error(modes: List[str]) -> str:
    """Error Analysis (Schema Violations) — collected from per-mode txt (Section 6)."""
    lines = [_section("8", "Error Analysis (Schema Violations)")]
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "6")
        lines.append(content if content.strip() else "  (tidak ada data)")
    return "\n".join(lines)


def _section9_deep_error(modes: List[str]) -> str:
    """Error Root Cause Distribution (Deep Analysis) — collected from per-mode txt (Section 7)."""
    lines = [_section("9", "Error Root Cause Distribution (Deep Analysis)")]
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "7")
        lines.append(content if content.strip() else "  (tidak ada data)")
    return "\n".join(lines)


def _section10_failure_patterns(modes: List[str]) -> str:
    """EX Failure Pattern Analysis — collected from per-mode txt (Section 8)."""
    lines = [_section("10", "Execution (EX) Failure Pattern Analysis")]
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "8")
        lines.append(content if content.strip() else "  (tidak ada data)")
    return "\n".join(lines)


def _section11_splade(modes: List[str]) -> str:
    """SPLADE Retrieval Quality — collected from per-mode txt (Section 10)."""
    lines = [_section("11", "SPLADE Retrieval Quality")]
    lines.append(
        "\n  Mengukur kualitas schema retrieval: apakah tabel dan kolom yang dibutuhkan\n"
        "  berhasil diambil oleh SPLADE sebelum SQL generation.\n"
    )
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "10")
        lines.append(content if content.strip() else "  (tidak ada data — mode ini tidak menggunakan SPLADE)")
    return "\n".join(lines)


def _section12_statistical_mcnemar(modes: List[str]) -> str:
    """Statistical Significance Analysis (McNemar's Test & Latency Distribution)."""
    lines = [_section("12", "Statistical Significance Test (McNemar's Test & Latency)")]
    lines.append(
        "\n  Menguji signifikansi statistik perbedaan performa antar-konfigurasi (ablation pairs)\n"
        "  menggunakan Uji McNemar (exact binomial test) pada metrik EX (Execution Accuracy)\n"
        "  dan EM (Exact Set Match). Tingkat signifikansi statistik: alpha = 0.05.\n"
    )

    # Load detail records
    records: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in modes}
    
    # Check possible paths for combined detail csv
    possible_csvs = [
        RESULTS_DIR / "02_detail_per_query" / "detail_all_modes.csv",
        RESULTS_DIR / "evaluasi_q1_all_modes_detail.csv",
        BASE_DIR / "results" / "02_detail_per_query" / "detail_all_modes.csv",
    ]
    for csv_path in possible_csvs:
        if csv_path.exists():
            try:
                with csv_path.open("r", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        m = row.get("mode")
                        if m in records:
                            tid = int(row.get("test_id", 0))
                            ex_val = row.get("execution_match", "").strip()
                            em_val = row.get("exact_match", "").strip()
                            f1_val = float(row.get("f1", 0.0) or 0.0)
                            fp_val = int(row.get("fp", 0) or 0)
                            fn_val = int(row.get("fn", 0) or 0)
                            rt_val = float(row.get("runtime_s", 0.0) or 0.0) if row.get("runtime_s") else None
                            
                            is_ex = ex_val in ("1", "1.0", "True", "true")
                            is_em = em_val in ("1", "1.0", "True", "true") or (f1_val >= 1.0 and fp_val == 0 and fn_val == 0)
                            
                            records[m][tid] = {
                                "ex": is_ex,
                                "em": is_em,
                                "runtime_s": rt_val,
                            }
                if any(records[m] for m in modes):
                    break
            except Exception:
                pass

    # Fallback to per-mode detail csv if needed
    for m in modes:
        if not records[m]:
            per_csv = BY_MODE_DIR / m / "detail.csv"
            if per_csv.exists():
                try:
                    with per_csv.open("r", encoding="utf-8-sig") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            tid = int(row.get("test_id", 0))
                            ex_val = row.get("execution_match", "").strip()
                            em_val = row.get("exact_match", "").strip()
                            f1_val = float(row.get("f1", 0.0) or 0.0)
                            fp_val = int(row.get("fp", 0) or 0)
                            fn_val = int(row.get("fn", 0) or 0)
                            rt_val = float(row.get("runtime_s", 0.0) or 0.0) if row.get("runtime_s") else None
                            is_ex = ex_val in ("1", "1.0", "True", "true")
                            is_em = em_val in ("1", "1.0", "True", "true") or (f1_val >= 1.0 and fp_val == 0 and fn_val == 0)
                            records[m][tid] = {
                                "ex": is_ex,
                                "em": is_em,
                                "runtime_s": rt_val,
                            }
                except Exception:
                    pass

    # Helper McNemar exact
    def _run_mcnemar(dict_a: Dict[int, Dict[str, Any]], dict_b: Dict[int, Dict[str, Any]], metric_key: str):
        c_ids = sorted(set(dict_a.keys()).intersection(set(dict_b.keys())))
        if not c_ids:
            return 0, 0, 0, 0, 1.0, 0.0
        n11 = sum(1 for tid in c_ids if dict_a[tid][metric_key] and dict_b[tid][metric_key])
        n10 = sum(1 for tid in c_ids if dict_a[tid][metric_key] and not dict_b[tid][metric_key])
        n01 = sum(1 for tid in c_ids if not dict_a[tid][metric_key] and dict_b[tid][metric_key])
        n00 = sum(1 for tid in c_ids if not dict_a[tid][metric_key] and not dict_b[tid][metric_key])
        n_disc = n10 + n01
        k = min(n10, n01)
        if n_disc == 0:
            pval = 1.0
        else:
            pval = 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0 ** n_disc)
            pval = min(1.0, pval)
        return n11, n10, n01, n00, pval, float(k)

    # Pairs to evaluate
    pair_defs = [
        ("qd_splade", "baseline", "QD + SPLADE (Full Pipeline)", "Baseline"),
        ("only_splade", "baseline", "SPLADE Only", "Baseline"),
        ("only_qd", "baseline", "CoT Only", "Baseline"),
        ("qd_splade", "only_splade", "QD + SPLADE", "SPLADE Only (Dampak CoT)"),
        ("qd_splade", "only_qd", "QD + SPLADE", "CoT Only (Dampak SPLADE)"),
        ("only_splade", "only_qd", "SPLADE Only", "CoT Only"),
    ]

    # Section 12.1: Execution Accuracy (EX)
    lines.append("  ── 1. Uji McNemar — Execution Accuracy (EX) ──\n")
    lines.append("  Menguji apakah peningkatan/penurunan akurasi eksekusi signifikan secara statistik.\n")
    
    for m_b, m_a, label_b, label_a in pair_defs:
        if m_a not in records or m_b not in records or not records[m_a] or not records[m_b]:
            continue
        n11, n10, n01, n00, pval, stat = _run_mcnemar(records[m_a], records[m_b], "ex")
        lines.append(f"  [{label_b.upper()} vs {label_a.upper()}]")
        lines.append(f"    - Sama-sama Benar (n11)                 : {n11}")
        lines.append(f"    - Sama-sama Salah (n00)                 : {n00}")
        lines.append(f"    - {label_a} Benar, {label_b} Salah (n10/Regresi)  : {n10}")
        lines.append(f"    - {label_a} Salah, {label_b} Benar (n01/Perbaikan): {n01}")
        lines.append(f"    >> P-Value   : {pval:.4f}")
        lines.append(f"    >> Statistic : {stat:.1f}")
        if pval < 0.01:
            lines.append("    >> KESIMPULAN: Perubahan performa SANGAT SIGNIFIKAN (p < 0.01).\n")
        elif pval < 0.05:
            lines.append("    >> KESIMPULAN: Perubahan performa SIGNIFIKAN (p < 0.05).\n")
        else:
            lines.append("    >> KESIMPULAN: Perubahan performa TIDAK SIGNIFIKAN (p >= 0.05).\n")

    # Section 12.2: Exact Set Match (EM)
    lines.append("  ── 2. Uji McNemar — Exact Set Match (EM) ──\n")
    lines.append("  Menguji apakah kecocokan komponen SQL prediksi identik signifikan secara statistik.\n")
    
    for m_b, m_a, label_b, label_a in pair_defs:
        if m_a not in records or m_b not in records or not records[m_a] or not records[m_b]:
            continue
        n11, n10, n01, n00, pval, stat = _run_mcnemar(records[m_a], records[m_b], "em")
        lines.append(f"  [{label_b.upper()} vs {label_a.upper()}]")
        lines.append(f"    - Sama-sama Benar (n11)                 : {n11}")
        lines.append(f"    - Sama-sama Salah (n00)                 : {n00}")
        lines.append(f"    - {label_a} Benar, {label_b} Salah (n10/Regresi)  : {n10}")
        lines.append(f"    - {label_a} Salah, {label_b} Benar (n01/Perbaikan): {n01}")
        lines.append(f"    >> P-Value   : {pval:.4f}")
        lines.append(f"    >> Statistic : {stat:.1f}")
        if pval < 0.01:
            lines.append("    >> KESIMPULAN: Perubahan performa SANGAT SIGNIFIKAN (p < 0.01).\n")
        elif pval < 0.05:
            lines.append("    >> KESIMPULAN: Perubahan performa SIGNIFIKAN (p < 0.05).\n")
        else:
            lines.append("    >> KESIMPULAN: Perubahan performa TIDAK SIGNIFIKAN (p >= 0.05).\n")

    # Section 12.3: Ringkasan Tabel McNemar
    lines.append("  ── 3. Matriks Ringkasan Uji Signifikansi (Summary Table) ──\n")
    header = f"  {'Pair Comparison':<36} | {'Metrik':<6} | {'n11':<5} | {'n00':<5} | {'n10':<5} | {'n01':<5} | {'p-value':<8} | {'Signifikan?'}"
    lines.append(header)
    lines.append("  " + "-" * len(header))
    for m_b, m_a, label_b, label_a in pair_defs:
        if m_a not in records or m_b not in records or not records[m_a] or not records[m_b]:
            continue
        for met in ("ex", "em"):
            n11, n10, n01, n00, pval, stat = _run_mcnemar(records[m_a], records[m_b], met)
            sig_txt = "Ya (p<0.05)" if pval < 0.05 else "Tidak (p>=0.05)"
            comp_lbl = f"{m_b} vs {m_a}"
            lines.append(f"  {comp_lbl:<36} | {met.upper():<6} | {n11:<5} | {n00:<5} | {n10:<5} | {n01:<5} | {pval:<8.4f} | {sig_txt}")

    # Section 12.4: Latensi
    lines.append("\n\n  ── 4. Analisis Distribusi Latensi (Waktu Inferensi) ──\n")
    lines.append(f"  {'Konfigurasi':<32} | {'Median (s)':<12} | {'IQR (s)':<12} | {'P95 (s)':<12}")
    lines.append("  " + "-" * 74)
    for m in modes:
        lats = sorted([d["runtime_s"] for d in records[m].values() if d["runtime_s"] is not None])
        if not lats:
            lines.append(f"  {m:<32} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12}")
            continue
        def _pct(arr, p):
            idx = (len(arr) - 1) * p
            low = int(idx)
            high = min(low + 1, len(arr) - 1)
            weight = idx - low
            return arr[low] * (1 - weight) + arr[high] * weight
        med = _pct(lats, 0.50)
        q1 = _pct(lats, 0.25)
        q3 = _pct(lats, 0.75)
        p95 = _pct(lats, 0.95)
        iqr = q3 - q1
        label = MODE_LABEL.get(m, m)
        lines.append(f"  {label:<32} | {med:<12.2f} | {iqr:<12.2f} | {p95:<12.2f}")

    return "\n".join(lines)


def _stage_sections() -> List[str]:
    """Section 13 (SPLADE) & 14 (Query Decomposition) dari 02_stage_analysis_qd_splade.py."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "stage_analysis_qd_splade", SCRIPT_DIR / "02_stage_analysis_qd_splade.py"
        )
        sa = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sa)
        s_txt, q_txt, c_txt, js, rows = sa.build_sections()
        sa.OUT_DIR.mkdir(parents=True, exist_ok=True)
        sa.write_detail_csv(sa.OUT_DIR / "stage_analysis_per_query.csv", rows)
        (sa.OUT_DIR / "stage_analysis_summary.json").write_text(
            json.dumps(js, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as e:
        print(f"  [WARN] Stage analysis (SPLADE/QD) dilewati: {type(e).__name__}: {e}")
        return []
    return [
        _section("13", "SPLADE Retrieval Performance (Stage-Level)") + "\n" + s_txt,
        _section("14", "Query Decomposition Performance (Stage-Level)") + "\n" + q_txt,
        _section("15", "Perbandingan SPLADE vs Query Decomposition") + "\n" + c_txt,
    ]


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Merge per-mode evaluation .txt files into a single all-modes report."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=ALL_MODES,
        help=f"Mode(s) to include (default: all). Choices: {ALL_MODES}",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(RESULTS_DIR / "01_summary" / "report_all_modes.txt"),
        help="Output file path (default: results/01_summary/report_all_modes.txt)",
    )
    args = parser.parse_args()

    modes = [m for m in args.modes if m in ALL_MODES]
    if not modes:
        print(f"[ERROR] Tidak ada mode yang valid. Pilih dari: {ALL_MODES}")
        return

    # ── Check available modes ──────────────────────────────────────────────
    available = []
    for mode in modes:
        json_path = BY_MODE_DIR / mode / "summary.json"
        txt_path  = BY_MODE_DIR / mode / "report.txt"
        if json_path.exists() or txt_path.exists():
            available.append(mode)
        else:
            print(f"  [SKIP] Mode '{mode}': tidak ada file output di results/05_by_mode/{mode}/")

    if not available:
        print("[ERROR] Tidak ada mode yang memiliki output. Jalankan evaluasi terlebih dahulu.")
        return

    modes = available
    print(f"[Merge] Mode yang digabung: {modes}")

    # ── Load JSON summaries ────────────────────────────────────────────────
    summaries: Dict[str, Any] = {}
    for mode in modes:
        data = _load_json(mode)
        if data:
            summaries[mode] = data
            print(f"  [OK] JSON summary loaded: {mode}")
        else:
            summaries[mode] = None
            print(f"  [WARN] JSON summary tidak ditemukan untuk mode: {mode}")

    # ── Build report ───────────────────────────────────────────────────────
    now     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    toc = (
        "\nDAFTAR ISI\n"
        "  Section 1  : Overall Benchmark Summary\n"
        "  Section 2  : Ablation Comparison Table (All Modes)\n"
        "  Section 3  : Performance by Query Difficulty\n"
        "  Section 4  : Fine-Grained SQL Clause Component F1\n"
        "  Section 5  : Performance by Query Structural Complexity\n"
        "  Section 6  : Computational Efficiency (Latency Breakdown)\n"
        "  Section 7  : Schema Validity & Retrieval Diagnostics\n"
        "  Section 8  : Detailed Per-Mode Summary Reports\n"
        "  Section 9  : Deep Error Analysis Pointer\n"
        "  Section 10 : Query-Level Comparison Highlights\n"
        "  Section 11 : Key Findings\n"
        "  Section 12 : Statistical Significance Test (McNemar & Latency)\n"
        "  Section 13 : SPLADE Retrieval Performance (Stage-Level)\n"
        "  Section 14 : Query Decomposition Performance (Stage-Level)\n"
        "  Section 15 : Perbandingan SPLADE vs Query Decomposition\n"
    )
    report_parts = [
        _hr("="),
        "  Q1 Journal Evaluation Report — ALL MODES",
        _hr("="),
        f"Generated : {now}",
        f"Modes     : {', '.join(modes)}",
        toc,
        "",
        _section1(modes, summaries),
        _section2(modes, summaries),
        _section3(modes, summaries),
        _section4_comparison(modes, summaries),
        _section5(modes, summaries),
        _section6_latency(modes, summaries),
        _section7_reasoning(modes, summaries),
        _section8_error(modes),
        _section9_deep_error(modes),
        _section10_failure_patterns(modes),
        _section11_splade(modes),
        _section12_statistical_mcnemar(modes),
        *_stage_sections(),
        "\n" + _hr("="),
        "  END OF REPORT",
        _hr("=") + "\n",
    ]

    full_report = "\n".join(report_parts)
    out_path.write_text(full_report, encoding="utf-8")
    print(f"\n[Done] Laporan all-modes disimpan ke:\n  {out_path}")


if __name__ == "__main__":
    main()
