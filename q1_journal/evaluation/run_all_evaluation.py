# -*- coding: utf-8 -*-
"""
run_all_evaluation.py
---------------------
Master runner script untuk menjalankan seluruh pipeline evaluasi Q1 Journal
pada folder `q1_journal/evaluation/script/` untuk SEMUA mode
(`qd_splade`, `only_qd`, `only_splade`, `baseline`) secara berurutan.

Seluruh parsing SQL, canonicalization, ekstraksi komponen, dan validasi skema
di dalam pipeline ini 100% menggunakan AST `sqlglot` (tanpa parser SQL custom).

Urutan Eksekusi:
  1. script/evaluasi_q1_final.py --all-modes --deep-errors
     -> Evaluasi utama semua 4 mode (EX, EM, Component F1, Schema Validity,
        Deep Error Analysis per-test, dan Uji Statistik McNemar/Latensi).
  2. script/stage_analysis_qd_splade.py
     -> Evaluasi per-tahap SPLADE Retrieval & Query Decomposition (QD)
        serta perbandingan head-to-head SPLADE vs QD pada semua mode.
  3. script/merge_all_modes.py --modes qd_splade only_qd only_splade baseline
     -> Menggabungkan seluruh hasil evaluasi dan stage analysis (Section 1-15)
        ke dalam `results/evaluasi_q1_all_modes.txt`.
  4. script/error_analysis_final.py
     -> Analisis taksonomi error & kegagalan lintas seluruh 4 mode
        ke dalam `results/error_analysis/`.
  5. script/generate_evaluation_charts.py
     -> Membuat 25 jenis grafik publikasi Q1 (PNG 300 DPI & PDF vektor)
        ke dalam `figures/`.

Usage:
  python q1_journal/evaluation/run_all_evaluation.py
  python q1_journal/evaluation/run_all_evaluation.py --use-default-pg
  python q1_journal/evaluation/run_all_evaluation.py --skip-charts
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EVAL_DIR   = Path(__file__).resolve().parent
SCRIPT_DIR = EVAL_DIR / "scripts"
ALL_MODES  = ["qd_splade", "only_qd", "only_splade", "baseline"]


def _verify_sqlglot() -> str:
    try:
        import sqlglot
        return getattr(sqlglot, "__version__", "installed")
    except ImportError as exc:
        print(
            "[ERROR] Pustaka `sqlglot` belum terpasang di environment Python ini.\n"
            "        Pasang terlebih dahulu dengan: pip install sqlglot"
        )
        raise SystemExit(1) from exc


def _run_step(step_no: int, total_steps: int, title: str, cmd: List[str]) -> Tuple[bool, float]:
    bar = "=" * 76
    print(f"\n{bar}")
    print(f"  [STEP {step_no}/{total_steps}] {title}")
    print(f"  Command : {' '.join(str(c) for c in cmd)}")
    print(bar)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(EVAL_DIR))
    elapsed = time.perf_counter() - t0
    ok = proc.returncode == 0
    status = "SUKSES" if ok else f"GAGAL (exit code {proc.returncode})"
    print(f"\n  --> [{status}] Selesai dalam {elapsed:.2f} detik.")
    return ok, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Jalankan seluruh skrip evaluasi di q1_journal/evaluation/script untuk semua mode."
    )
    parser.add_argument(
        "--use-default-pg",
        action="store_true",
        help="Teruskan --use-default-pg ke evaluasi_q1_final.py untuk menghitung ulang EX via PostgreSQL.",
    )
    parser.add_argument(
        "--skip-charts",
        action="store_true",
        help="Lewati pembuatan grafik (generate_evaluation_charts.py).",
    )
    args = parser.parse_args()

    sqlglot_ver = _verify_sqlglot()

    eval_cmd = [
        sys.executable,
        str(SCRIPT_DIR / "01_evaluate_all_modes.py"),
        "--all-modes",
        "--deep-errors",
    ]
    if args.use_default_pg:
        eval_cmd.append("--use-default-pg")

    steps: List[Tuple[str, List[str]]] = [
        (
            "Evaluasi Utama Semua Mode + Deep Error Analysis (01_evaluate_all_modes.py)",
            eval_cmd,
        ),
        (
            "Analisis Per-Tahap SPLADE vs Query Decomposition (02_stage_analysis_qd_splade.py)",
            [
                sys.executable,
                str(SCRIPT_DIR / "02_stage_analysis_qd_splade.py"),
            ],
        ),
        (
            "Penggabungan Laporan All Modes Section 1-15 (03_merge_all_modes_report.py)",
            [
                sys.executable,
                str(SCRIPT_DIR / "03_merge_all_modes_report.py"),
                "--modes",
                *ALL_MODES,
            ],
        ),
        (
            "Analisis Taksonomi Error Lintas Semua Mode (04_error_analysis.py)",
            [
                sys.executable,
                str(SCRIPT_DIR / "04_error_analysis.py"),
            ],
        ),
    ]

    if not args.skip_charts:
        steps.append(
            (
                "Pembuatan Grafik Evaluasi Publikasi (05_generate_charts.py)",
                [
                    sys.executable,
                    str(SCRIPT_DIR / "05_generate_charts.py"),
                ],
            )
        )

    print("=" * 76)
    print("  MASTER RUNNER EVALUASI TEXT-TO-SQL (ALL MODES — 100% SQLGLOT AST)")
    print("=" * 76)
    print(f"  Direktori Evaluasi : {EVAL_DIR}")
    print(f"  Direktori Script   : {SCRIPT_DIR}")
    print(f"  Mode Dievaluasi    : {', '.join(ALL_MODES)}")
    print(f"  SQL Parser Engine  : sqlglot v{sqlglot_ver} (MySQL AST)")
    print("=" * 76)

    t_start = time.perf_counter()
    results_log: List[Tuple[str, bool, float]] = []

    for idx, (title, cmd) in enumerate(steps, start=1):
        ok, elapsed = _run_step(idx, len(steps), title, cmd)
        results_log.append((title, ok, elapsed))
        if not ok:
            print(f"\n[ABORT] Pipeline dihentikan karena Step {idx} gagal.")
            return 1

    total_time = time.perf_counter() - t_start
    print("\n" + "=" * 76)
    print("  RINGKASAN EKSEKUSI PIPELINE EVALUASI (ALL MODES)")
    print("=" * 76)
    for idx, (title, ok, elapsed) in enumerate(results_log, start=1):
        st_lbl = "OK" if ok else "FAIL"
        print(f"  {idx}. [{st_lbl}] {title:<60} ({elapsed:5.2f}s)")
    print("-" * 76)
    print(f"  Total Waktu   : {total_time:.2f} detik")
    print(f"  Summary Dir   : {EVAL_DIR / 'results' / '01_summary'}")
    print(f"  Detail Dir    : {EVAL_DIR / 'results' / '02_detail_per_query'}")
    print(f"  Stage Report  : {EVAL_DIR / 'results' / '03_stage_splade_qd'}")
    print(f"  Error Report  : {EVAL_DIR / 'results' / '04_error_analysis'}")
    print(f"  By-Mode Dir   : {EVAL_DIR / 'results' / '05_by_mode'}")
    if not args.skip_charts:
        print(f"  Paper Figures : {EVAL_DIR / 'figures' / 'paper'}")
        print(f"  All Figures   : {EVAL_DIR / 'figures' / 'supplementary'}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

