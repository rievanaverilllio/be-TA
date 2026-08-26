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
  python merge_all_modes.py --modes cot_splade only_cot  # subset mode
  python merge_all_modes.py --out my_report.txt
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# =============================================================================
# Paths
# =============================================================================
BASE_DIR    = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
ALL_MODES   = ["cot_splade", "only_cot", "only_splade", "baseline"]

MODE_LABEL = {
    "cot_splade":  "CoT + SPLADE (Full Pipeline)",
    "only_cot":    "CoT Only (No SPLADE)",
    "only_splade": "SPLADE Only (No CoT)",
    "baseline":    "Baseline (No CoT, No SPLADE)",
}

DIFFICULTIES = ["Easy", "Medium", "Hard", "Extra (Nested Query)"]
CLAUSES      = ["TABLE", "SEL", "JOINON", "WHERE", "GROUP", "ORDER", "LIMIT"]

# =============================================================================
# Helpers
# =============================================================================

def _load_json(mode: str) -> Optional[Dict[str, Any]]:
    path = RESULTS_DIR / mode / f"evaluasi_q1_summary_{mode}.json"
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
            ("SQL Gen (Initial)", "sql_init"),
            ("SQL Gen (Correction)", "sql_corr"),
            ("SQL Gen (Total)", "sql_gen_total"),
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
                    row += _col(f"{v:.2f} s" if v else "N/A", col_w)
                else:
                    v = lat.get(key)
                    row += _col(f"{v:.2f} s" if v is not None else "N/A", col_w)
            lines.append("  " + row)
    return "\n".join(lines)


def _section7_reasoning(modes: List[str], summaries: Dict[str, Any]) -> str:
    """Reasoning & Self-Correction Effectiveness."""
    lines = [_section("7", "Reasoning & Self-Correction Effectiveness")]
    col_w = 20
    
    for diff in DIFFICULTIES:
        lines.append(f"\n  [{diff}]")
        header = _col("Metric", 28) + "".join(_col(m, col_w) for m in modes)
        lines.append("  " + header)
        lines.append("  " + "-" * (28 + col_w * len(modes)))
        metrics = [
            ("JOIN Prediction Acc", "join_acc", "pct"),
            ("NESTED Prediction Acc", "nested_acc", "pct"),
            ("Self-Correction Triggered", "self_correction_rate", "pct"),
            ("Table Recall @1", "table_recall_1", "pct"),
            ("Column Recall @K", "col_recall", "pct"),
        ]
        for label, key, fmt in metrics:
            row = _col(label, 28)
            for mode in modes:
                data = summaries.get(mode)
                bd = _by_diff(data, mode, diff) if data else None
                if not bd:
                    row += _col("N/A", col_w)
                    continue
                v = bd.get(key)
                if v is not None:
                    row += _col(f"{v*100:.2f}%" if fmt == "pct" else f"{v:.4f}", col_w)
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
        lines.append("  ── Component Matching (Micro) ──")
        lines.append(f"    Precision : {_f4(prec)}")
        lines.append(f"    Recall    : {_f4(rec)}")
        lines.append(f"    F1        : {_f4(f1)}")
        lines.append(f"    TP={tp}, FP={fp}, FN={fn}")
        lines.append("")
        lines.append("  ── Execution Accuracy ──")
        lines.append(f"    EX Rate   : {_pct(ex_rate).strip()}  ({ex_hits}/{ex_tot})")
        lines.append("")
        lines.append("  ── Component F1 per SQL Clause (Macro Avg) ──")
        cn = ov.get("component_n", {})
        cx = ov.get("component_exact", {})
        for cl in CLAUSES:
            v = cf.get(cl)
            n_val = cn.get(cl)
            x_val = cx.get(cl)
            if n_val is not None and x_val is not None:
                lines.append(f"    {cl:<7} : {_f4(v)}  ({x_val}/{n_val})")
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
                if v is not None and cn is not None and cx is not None:
                    row += _col(f"{v:.4f} ({cx}/{cn})", col_w)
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
            ex_r   = bd.get("ex_rate")
            ex_h   = bd.get("ex_hits", 0)
            schema = bd.get("schema_rate")
            rt     = bd.get("avg_runtime_s")
            lines.append(f"\n  [{diff}]  n={n}")
            lines.append(f"    Component F1  : {_f4(f1)}  (P={_f4(prec)}, R={_f4(rec)})")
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
    col_w = 18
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
                if v is not None and n_val is not None and x_val is not None:
                    row += _col(f"{v:.4f} ({x_val}/{n_val})", col_w)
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
    path = RESULTS_DIR / mode / f"evaluasi_q1_{mode}.txt"
    if not path.exists():
        return f"  [FILE TIDAK DITEMUKAN: {path.name}]"
    txt   = path.read_text(encoding="utf-8")
    block = _extract_section(txt, section_number)
    if not block:
        return f"  [SECTION {section_number} TIDAK DITEMUKAN]"
    return block


def _section6_error(modes: List[str]) -> str:
    """Error Analysis (Schema Violations) — collected from per-mode txt."""
    lines = [_section("6", "Error Analysis (Schema Violations)")]
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "6")
        lines.append(content if content.strip() else "  (tidak ada data)")
    return "\n".join(lines)


def _section6_5_deep_error(modes: List[str]) -> str:
    """Error Root Cause Distribution (Deep Analysis) — collected from per-mode txt."""
    lines = [_section("6.5", "Error Root Cause Distribution (Deep Analysis)")]
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "6.5")
        lines.append(content if content.strip() else "  (tidak ada data)")
    return "\n".join(lines)


def _section7_from_modes(modes: List[str]) -> str:
    """EX Failure Pattern Analysis — collected from per-mode txt."""
    lines = [_section("7", "EX Failure Pattern Analysis")]
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "7")
        lines.append(content if content.strip() else "  (tidak ada data)")
    return "\n".join(lines)


def _section8_latency(modes: List[str]) -> str:
    """Latency Breakdown Analysis — collected from per-mode txt."""
    lines = [_section("8", "Latency Breakdown Analysis")]
    lines.append(
        "\n  Avg latency per pipeline stage (detik), broken down by mode and difficulty.\n"
    )
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "8")
        lines.append(content if content.strip() else "  (tidak ada data — mode ini mungkin tidak memiliki stage yang sesuai)")
    return "\n".join(lines)


def _section9_splade(modes: List[str]) -> str:
    """SPLADE Retrieval Quality — collected from per-mode txt."""
    lines = [_section("9", "SPLADE Retrieval Quality")]
    lines.append(
        "\n  Mengukur kualitas schema retrieval: apakah tabel dan kolom yang dibutuhkan\n"
        "  berhasil diambil oleh SPLADE sebelum SQL generation.\n"
    )
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "9")
        lines.append(content if content.strip() else "  (tidak ada data — mode ini tidak menggunakan SPLADE)")
    return "\n".join(lines)


def _section10_cot(modes: List[str]) -> str:
    """CoT Reasoning Quality — collected from per-mode txt."""
    lines = [_section("10", "CoT Reasoning Quality")]
    lines.append(
        "\n  Mengukur akurasi prediksi CoT reasoning trace terhadap karakteristik\n"
        "  gold SQL: join_needed, nested_needed, heuristic override, retry count.\n"
    )
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "10")
        lines.append(content if content.strip() else "  (tidak ada data — mode ini tidak menggunakan CoT)")
    return "\n".join(lines)


def _section11_correction(modes: List[str]) -> str:
    """SQL Self-Correction Analysis — collected from per-mode txt."""
    lines = [_section("11", "SQL Self-Correction Analysis")]
    lines.append(
        "\n  Menganalisis efektivitas schema validation loop:\n"
        "  apakah self-correction membantu dan jenis violation apa yang paling sering.\n"
    )
    for mode in modes:
        lines.append(_mode_header(mode))
        content = _load_section_from_txt(mode, "11")
        lines.append(content if content.strip() else "  (tidak ada data)")
    return "\n".join(lines)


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
        default=str(RESULTS_DIR / "evaluasi_q1_all_modes.txt"),
        help="Output file path (default: results/evaluasi_q1_all_modes.txt)",
    )
    args = parser.parse_args()

    modes = [m for m in args.modes if m in ALL_MODES]
    if not modes:
        print(f"[ERROR] Tidak ada mode yang valid. Pilih dari: {ALL_MODES}")
        return

    # ── Check available modes ──────────────────────────────────────────────
    available = []
    for mode in modes:
        json_path = RESULTS_DIR / mode / f"evaluasi_q1_summary_{mode}.json"
        txt_path  = RESULTS_DIR / mode / f"evaluasi_q1_{mode}.txt"
        if json_path.exists() or txt_path.exists():
            available.append(mode)
        else:
            print(f"  [SKIP] Mode '{mode}': tidak ada file output di results/{mode}/")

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

    report_parts = [
        _hr("="),
        "  Q1 Journal Evaluation Report — ALL MODES",
        _hr("="),
        f"Generated : {now}",
        f"Modes     : {', '.join(modes)}",
        "",
        _section1(modes, summaries),
        _section2(modes, summaries),
        _section3(modes, summaries),
        _section4_comparison(modes, summaries),
        _section5(modes, summaries),
        _section6_latency(modes, summaries),
        _section7_reasoning(modes, summaries),
        _section6_error(modes),
        _section6_5_deep_error(modes),
        _section7_from_modes(modes),
        _section8_latency(modes),
        _section9_splade(modes),
        _section10_cot(modes),
        _section11_correction(modes),
        "\n" + _hr("="),
        "  END OF REPORT",
        _hr("=") + "\n",
    ]

    full_report = "\n".join(report_parts)
    out_path.write_text(full_report, encoding="utf-8")
    print(f"\n[Done] Laporan all-modes disimpan ke:\n  {out_path}")


if __name__ == "__main__":
    main()
