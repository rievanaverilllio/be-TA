# -*- coding: utf-8 -*-
"""
generate_evaluation_charts.py
-----------------------------
Skrip pembuatan visualisasi data evaluasi Text-to-SQL untuk Jurnal Q1 / Tesis (Skripsi).

Fitur & Karakteristik Desain:
  - Estetika Academic Publication Ready (IEEE / ACM / Springer standard):
      * Palet warna serasi, ramah colorblind, kontras tajam pada latar putih.
      * Despined axes (spines atas & kanan dihilangkan).
      * Gridlines horizontal halus di belakang data bars (zorder=0).
      * Anotasi nilai persentase / metrik otomatis di atas atau samping bar.
      * Tipografi proporsional dengan hierarki visual yang jelas.
      * Ekspor ganda: PNG resolusi tinggi (300 DPI) & PDF vektor (siap untuk LaTeX).
  - 21 Jenis Grafik Komprehensif:
      1. Overall Benchmark Metrics (EX, EM, Micro F1, Schema Validity)
      2. Execution Accuracy (EX) per Difficulty Level (Easy, Medium, Hard, Extra, Overall)
      3. Exact Set Match (EM) per Difficulty Level
      4. Fine-Grained SQL Clause Component F1 (TABLE, LIMIT, SELECT, ORDER, JOIN, WHERE, GROUP)
      5. Inference Latency & Accuracy-Latency Pareto Frontier (Dual Panel)
      6. Deconstructed Latency Breakdown per Pipeline Stage (SPLADE vs CoT vs SQL Gen)
      7. Error Taxonomy Distribution (Root Cause Failure Analysis)
      8. Performance by Query Structural Complexity (JOIN, Subquery, Aggregation)
       9. Master 4-in-1 Executive Summary Dashboard
       --- Grafik tambahan (10-21) ---
      10. EX dengan Wilson 95% Confidence Interval
      11. Heatmap EX: Mode x Difficulty
      12. Radar Component F1 per Mode
      13. Efek Berpasangan (Regresi/Perbaikan + McNemar p)
      14. Pola Hasil Lintas Mode (UpSet-style)
      15. SPLADE: EX per Bucket Recall & Retrieval vs Generation Failure
      16. Query Decomposition: Steps, Decomp Fail, Granularitas
      17. Primary Error Composition per Mode
      18. ECDF Latensi Inferensi
      19. EX vs Kompleksitas Gold SQL (JOIN & Jumlah Klausa)
      20. Delta EX vs Baseline per Difficulty
      21. Profil Hard Cases
      (Grafik 13-17, 19, 21 membutuhkan deep_analysis dari error_analysis_final.py)
  - Fleksibilitas Input & Fallback Otomatis:
      * Mendukung evaluasi_q1_all_modes_summary.json / csv dan evaluasi_q1_all_modes_detail.csv.
      * Deteksi otomatis folder `results` atau `results p`.
      * CLI options untuk custom input, output dir, DPI, dan filter grafik tertentu.

Penggunaan:
  python generate_evaluation_charts.py
  python generate_evaluation_charts.py --output-dir figures --dpi 300 --format both
  python generate_evaluation_charts.py --results-dir "results p"
  python generate_evaluation_charts.py --chart 1 2 9
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend untuk server/headless
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

# Konfigurasi Encoding Windows Console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# =============================================================================
# Konfigurasi Estetika & Palet Warna Akademik
# =============================================================================
FONT_FAMILY = "sans-serif"
plt.rcParams["font.family"] = FONT_FAMILY
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "Segoe UI", "Calibri"]
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.linewidth"] = 0.7

# Skema Warna Modus Penelitian (Harmonious Academic Palette)
# Baseline: Slate Gray, SPLADE: Vivid Sky Blue, CoT: Warm Amber, QD+SPLADE: Deep Indigo
MODE_PALETTE: Dict[str, str] = {
    "baseline":    "#475569",  # Slate Gray
    "only_splade": "#0284C7",  # Sky Blue / Cyan Accent
    "only_qd":     "#D97706",  # Warm Amber / Orange Ochre
    "qd_splade":   "#4338CA",  # Royal Indigo / Deep Violet (Proposed Pipeline)
}

# Label Publikasi Baku (konsisten dengan Tabel 1, Tabel 2, dan Gambar 1)
MODE_LABELS: Dict[str, str] = {
    "baseline":    "Baseline (No QD, No SPLADE)",
    "only_splade": "SPLADE (Schema Filtered)",
    "only_qd":     "QD (Full Schema)",
    "qd_splade":   "QD + SPLADE (Full Pipeline)",
}

# Singkatan Label untuk Ruang Terbatas (konsisten dengan Tabel 1, Tabel 2, dan Gambar 1)
MODE_SHORT_LABELS: Dict[str, str] = {
    "baseline":    "Baseline",
    "only_splade": "SPLADE",
    "only_qd":     "QD",
    "qd_splade":   "QD + SPLADE",
}

MODE_ORDER = ["baseline", "only_splade", "only_qd", "qd_splade"]
DIFFICULTY_ORDER = ["Easy", "Medium", "Hard", "Extra (Nested Query)", "ALL"]
DIFFICULTY_DISPLAY = {
    "Easy": "Easy\n(N=25)",
    "Medium": "Medium\n(N=25)",
    "Hard": "Hard\n(N=25)",
    "Extra (Nested Query)": "Extra / Nested\n(N=25)",
    "ALL": "Overall\n(N=100)",
}

# =============================================================================
# Helper Pembersihan & Format Data
# =============================================================================
def apply_academic_styling(ax: plt.Axes, title: str = "", xlabel: str = "", ylabel: str = "", grid_axis: str = "y") -> None:
    """Menerapkan styling jurnal yang bersih: hilangkan top/right spine, tambahkan grid lembut."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=9.5)
    
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, linestyle="--", alpha=0.7, color="#E2E8F0", zorder=0)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, linestyle="--", alpha=0.7, color="#E2E8F0", zorder=0)
        
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#0F172A")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10.5, fontweight="semibold", labelpad=8, color="#1E293B")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="semibold", labelpad=8, color="#1E293B")


PAPER_FIGURE_MAP: Dict[str, str] = {
    "03_exact_match_by_difficulty":          "Gambar_3_em_by_difficulty",
    "26_ex_and_executability_by_difficulty": "Gambar_4_ex_and_executability_by_difficulty",
    "04_sql_clause_component_f1":            "Gambar_5_clause_component_f1",
    "22_error_distribution_heatmap":         "Gambar_6_error_distribution_heatmap",
}


def save_figure(fig: plt.Figure, output_dir: Path, filename_base: str, dpi: int = 300, export_format: str = "both") -> List[Path]:
    """Menyimpan grafik ke supplementary/(png|pdf) dan menyalin 4 gambar utama naskah ke paper/."""
    supp_png_dir = output_dir / "supplementary" / "png"
    supp_pdf_dir = output_dir / "supplementary" / "pdf"
    paper_png_dir = output_dir / "paper"
    paper_pdf_dir = output_dir / "paper" / "pdf"
    supp_png_dir.mkdir(parents=True, exist_ok=True)
    supp_pdf_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[Path] = []
    paper_name = PAPER_FIGURE_MAP.get(filename_base)
    
    if export_format in ("png", "both"):
        png_path = supp_png_dir / f"{filename_base}.png"
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.18, facecolor="white", edgecolor="none")
        saved_files.append(png_path)
        if paper_name:
            paper_png_dir.mkdir(parents=True, exist_ok=True)
            p_png = paper_png_dir / f"{paper_name}.png"
            fig.savefig(p_png, dpi=dpi, bbox_inches="tight", pad_inches=0.18, facecolor="white", edgecolor="none")
            saved_files.append(p_png)
        
    if export_format in ("pdf", "both"):
        pdf_path = supp_pdf_dir / f"{filename_base}.pdf"
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.18, facecolor="white", edgecolor="none")
        saved_files.append(pdf_path)
        if paper_name:
            paper_pdf_dir.mkdir(parents=True, exist_ok=True)
            p_pdf = paper_pdf_dir / f"{paper_name}.pdf"
            fig.savefig(p_pdf, format="pdf", bbox_inches="tight", pad_inches=0.18, facecolor="white", edgecolor="none")
            saved_files.append(p_pdf)
        
    plt.close(fig)
    return saved_files


# =============================================================================
# Kelas Loader Data Evaluasi
# =============================================================================
class EvaluationDataLoader:
    """Memuat dan memvalidasi file ringkasan dan detail evaluasi."""
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.results_dir = self._detect_results_dir()
        self.summary_json_path = self.results_dir / "01_summary" / "summary_all_modes.json"
        self.summary_csv_path  = self.results_dir / "01_summary" / "summary_all_modes.csv"
        self.detail_csv_path   = self.results_dir / "02_detail_per_query" / "detail_all_modes.csv"
        # Fallback ke struktur lama bila belum dirombak
        if not self.summary_json_path.exists():
            self.summary_json_path = self.results_dir / "evaluasi_q1_all_modes_summary.json"
        if not self.summary_csv_path.exists():
            self.summary_csv_path = self.results_dir / "evaluasi_q1_all_modes_summary.csv"
        if not self.detail_csv_path.exists():
            self.detail_csv_path = self.results_dir / "evaluasi_q1_all_modes_detail.csv"
        
        self.summary_json: Optional[Dict[str, Any]] = None
        self.summary_df: Optional[pd.DataFrame] = None
        self.detail_df: Optional[pd.DataFrame] = None
        self.error_counts: Dict[str, Dict[str, int]] = {}
        self.deep: Optional[Dict[str, Any]] = None
        self.error_json: Optional[Dict[str, Any]] = None
        
        self._load_data()

    def _detect_results_dir(self) -> Path:
        """Mencari direktori results yang paling lengkap."""
        candidates = [
            self.base_dir / "results",
            self.base_dir.parent / "inference" / "q1_results"
        ]
        for p in candidates:
            if (p / "01_summary" / "summary_all_modes.csv").exists() or (p / "evaluasi_q1_all_modes_summary.csv").exists():
                return p
        return self.base_dir / "results"

    def _load_data(self) -> None:
        if self.summary_json_path.exists():
            try:
                with open(self.summary_json_path, "r", encoding="utf-8") as f:
                    self.summary_json = json.load(f)
            except Exception as e:
                print(f"[WARN] Gagal membaca summary JSON: {e}")

        if self.summary_csv_path.exists():
            try:
                self.summary_df = pd.read_csv(self.summary_csv_path)
            except Exception as e:
                print(f"[WARN] Gagal membaca summary CSV: {e}")

        if self.detail_csv_path.exists():
            try:
                self.detail_df = pd.read_csv(self.detail_csv_path)
            except Exception as e:
                print(f"[WARN] Gagal membaca detail CSV: {e}")

        self._load_error_analysis()

    def _load_error_analysis(self) -> None:
        """Memuat statistik taksonomi error dari JSON error analysis atau menghitung on-the-fly."""
        # 1. Coba baca dari folder 04_error_analysis atau error_analysis
        error_dirs = [
            self.results_dir / "04_error_analysis",
            self.results_dir / "error_analysis",
            self.base_dir / "results" / "04_error_analysis",
        ]
        for edir in error_dirs:
            if edir.exists():
                json_files = []
                preferred = edir / "error_taxonomy_summary.json"
                if preferred.exists():
                    json_files.append(preferred)
                json_files.extend(sorted(edir.glob("error_analysis_*.json"), key=os.path.getmtime, reverse=True))
                if json_files:
                    try:
                        with open(json_files[0], "r", encoding="utf-8") as f:
                            data = json.load(f)
                            self.error_json = data
                            self.deep = data.get("deep_analysis")
                            for mode, mdata in data.get("by_mode", {}).items():
                                self.error_counts[mode] = mdata.get("error_counts", {})
                            if self.error_counts:
                                return
                    except Exception as e:
                        print(f"[WARN] Gagal mem-parse error analysis JSON {json_files[0]}: {e}")

        # 2. Fallback: Ekstraksi taksonomi error langsung dari detail_df jika file JSON belum ada
        if self.detail_df is not None:
            self.error_counts = self._compute_errors_from_detail(self.detail_df)

    @staticmethod
    def _compute_errors_from_detail(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
        res: Dict[str, Dict[str, int]] = {m: {} for m in MODE_ORDER}
        for mode in MODE_ORDER:
            sub = df[df["mode"] == mode]
            counts = {
                "EXEC_CRASH": int(((sub["pred_sql_exec_ok"] == 0) & (sub["gold_sql_exec_ok"] == 1)).sum()),
                "RESULT_MISMATCH": int(((sub["pred_sql_exec_ok"] == 1) & (sub["execution_match"] == 0)).sum()),
                "WRONG_SELECT": int((sub["sel_f1"] < 0.5).sum()),
                "WRONG_WHERE": int((sub["where_f1"] < 0.5).sum()),
                "WRONG_GROUP": int((sub["group_f1"] < 0.5).sum()),
                "WRONG_ORDER": int((sub["order_f1"] < 0.5).sum()),
                "MISSING_JOIN": int(((sub["gold_is_join"] == 1) & (sub["joinon_f1"] == 0)).sum()),
                "WRONG_JOIN": int(((sub["gold_is_join"] == 1) & (sub["joinon_f1"] > 0) & (sub["joinon_f1"] < 0.5)).sum()),
                "WRONG_LIMIT": int((sub["limit_f1"] < 0.5).sum()),
            }
            res[mode] = counts
        return res


# =============================================================================
# Generator Fungsi Grafik
# =============================================================================

def plot_01_overall_benchmark_metrics(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 1: Perbandingan Metrik Evaluasi Utama Lintas Modus Ablasi ($N=100$).
    Metrik: Execution Accuracy (EX), Exact Match (EM), Component Micro-F1, Schema Validity.
    """
    df = loader.summary_df
    if df is None:
        print("[SKIP] Chart 1: summary_df tidak tersedia.")
        return []

    overall_df = df[df["difficulty"].str.upper() == "ALL"].copy()
    if overall_df.empty:
        overall_df = df.groupby("mode").tail(1)

    metrics = [
        ("ex_rate", "Execution Accuracy\n(EX Rate)"),
        ("em_rate", "Exact Set Match\n(EM Rate)"),
        ("micro_f1", "Component Micro-F1\n(F1 Score)"),
        ("schema_rate", "Schema Validity\n(Valid DB Rate)"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(metrics))
    total_modes = len(MODE_ORDER)
    bar_width = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_width, (total_modes - 1) / 2 * bar_width, total_modes)

    for i, mode in enumerate(MODE_ORDER):
        row = overall_df[overall_df["mode"] == mode]
        if row.empty:
            continue
        vals = [row.iloc[0][col] * 100 if col != "micro_f1" else row.iloc[0][col] * 100 for col, _ in metrics]
        color = MODE_PALETTE.get(mode, "#333333")
        label = MODE_LABELS.get(mode, mode)
        
        bars = ax.bar(x + offsets[i], vals, width=bar_width, label=label, color=color,
                      edgecolor="#1E293B", linewidth=0.6, zorder=3)
        
        # Anotasi persentase di atas setiap bar
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=10.5, fontweight="semibold")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    
    apply_academic_styling(
        ax,
        title="Comprehensive Benchmark Performance Across Ablation Configurations (N = 100 Queries)",
        ylabel="Score / Rate (%)",
        grid_axis="y"
    )
    
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
              fontsize=9.5, loc="upper right", ncol=2)
    
    plt.tight_layout()
    return save_figure(fig, out_dir, "01_overall_benchmark_metrics", dpi=dpi, export_format=fmt)


def plot_02_execution_accuracy_by_difficulty(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 2: Execution Accuracy (EX) Berdasarkan Tingkat Kesulitan Kueri Operasional.
    Melihat degradasi performa dari Easy -> Medium -> Hard -> Extra (Nested Query).
    """
    df = loader.summary_df
    if df is None:
        return []

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    x = np.arange(len(DIFFICULTY_ORDER))
    total_modes = len(MODE_ORDER)
    bar_width = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_width, (total_modes - 1) / 2 * bar_width, total_modes)

    for i, mode in enumerate(MODE_ORDER):
        vals = []
        for diff in DIFFICULTY_ORDER:
            row = df[(df["mode"] == mode) & (df["difficulty"] == diff)]
            val = row.iloc[0]["ex_rate"] * 100 if not row.empty else 0.0
            vals.append(val)

        color = MODE_PALETTE.get(mode, "#333333")
        label = MODE_LABELS.get(mode, mode)
        bars = ax.bar(x + offsets[i], vals, width=bar_width, label=label, color=color,
                      edgecolor="#1E293B", linewidth=0.6, zorder=3)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.0f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels([DIFFICULTY_DISPLAY.get(d, d) for d in DIFFICULTY_ORDER], fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 88)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    
    apply_academic_styling(
        ax,
        title="Execution Accuracy (EX) by Operational Query Difficulty",
        xlabel="Operational Query Difficulty Category & Sample Size",
        ylabel="Execution Accuracy (%)",
        grid_axis="y"
    )
    
    # Garis pemisah vertikal lembut untuk membedakan kategori ALL/Overall
    ax.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(3.55, 68, "Cumulative\nBenchmark", fontsize=8.5, color="#64748B", fontstyle="italic")

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
              fontsize=9.5, loc="upper right", ncol=2)

    plt.tight_layout()
    return save_figure(fig, out_dir, "02_execution_accuracy_by_difficulty", dpi=dpi, export_format=fmt)


def plot_03_exact_match_by_difficulty(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 3: Exact Set Match (EM) Berdasarkan Tingkat Kesulitan Kueri.
    Menggambarkan ketepatan himpunan komponen SQL kanonik terhadap Gold SQL.
    """
    df = loader.summary_df
    if df is None:
        return []

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    x = np.arange(len(DIFFICULTY_ORDER))
    total_modes = len(MODE_ORDER)
    bar_width = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_width, (total_modes - 1) / 2 * bar_width, total_modes)

    for i, mode in enumerate(MODE_ORDER):
        vals = []
        for diff in DIFFICULTY_ORDER:
            row = df[(df["mode"] == mode) & (df["difficulty"] == diff)]
            val = row.iloc[0]["em_rate"] * 100 if not row.empty else 0.0
            vals.append(val)

        color = MODE_PALETTE.get(mode, "#333333")
        label = MODE_LABELS.get(mode, mode)
        bars = ax.bar(x + offsets[i], vals, width=bar_width, label=label, color=color,
                      edgecolor="#1E293B", linewidth=0.6, zorder=3)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.0f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3.5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels([DIFFICULTY_DISPLAY.get(d, d) for d in DIFFICULTY_ORDER], fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 82)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    
    apply_academic_styling(
        ax,
        title="Exact Set Match (EM) by Query Difficulty",
        xlabel="Query Difficulty Category & Sample Size",
        ylabel="Exact Set Match Rate (%)",
        grid_axis="y"
    )
    ax.set_title("Exact Set Match (EM) by Query Difficulty", fontsize=12.5, fontweight="bold", pad=16, color="#0F172A")

    ax.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(3.55, 58, "Cumulative\nBenchmark", fontsize=8.5, color="#64748B", fontstyle="italic")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
              fontsize=9.5, loc="upper right", ncol=2)

    plt.tight_layout()
    return save_figure(fig, out_dir, "03_exact_match_by_difficulty", dpi=dpi, export_format=fmt)


def plot_04_sql_clause_component_f1(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 4: Component Matching F1 per Klausa SQL
    (Rata-rata makro atas pertanyaan yang memuat klausa terkait pada SQL acuan atau prediksi).
    Klausa: TABLE, LIMIT, SELECT, ORDER BY, JOIN/ON, WHERE, GROUP BY.
    """
    df = loader.summary_df
    if df is None:
        return []

    overall_df = df[df["difficulty"].str.upper() == "ALL"]
    if overall_df.empty:
        overall_df = df.groupby("mode").tail(1)

    clauses = [
        ("table_f1", "TABLE"),
        ("limit_f1", "LIMIT"),
        ("sel_f1", "SELECT"),
        ("order_f1", "ORDER BY"),
        ("joinon_f1", "JOIN / ON"),
        ("where_f1", "WHERE"),
        ("group_f1", "GROUP BY"),
    ]

    # Urutkan berdasarkan rata-rata F1 seluruh mode (dari termudah ke tersulit)
    avg_f1s = []
    for col, _ in clauses:
        avg_f1s.append(overall_df[col].mean())
    sorted_indices = np.argsort(avg_f1s)  # Nilai rendah di bawah, tinggi di atas
    clauses = [clauses[i] for i in sorted_indices]

    fig, ax = plt.subplots(figsize=(10.8, 7.2))
    y = np.arange(len(clauses))
    total_modes = len(MODE_ORDER)
    bar_height = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_height, (total_modes - 1) / 2 * bar_height, total_modes)

    for i, mode in enumerate(MODE_ORDER):
        row = overall_df[overall_df["mode"] == mode]
        vals = [row.iloc[0][col] if not row.empty else 0.0 for col, _ in clauses]
        color = MODE_PALETTE.get(mode, "#333333")
        label = MODE_LABELS.get(mode, mode)

        bars = ax.barh(y + offsets[i], vals, height=bar_height, label=label, color=color,
                       edgecolor="#1E293B", linewidth=0.6, zorder=3)

        for bar in bars:
            width = bar.get_width()
            if width > 0:
                ax.annotate(f"{width:.3f}",
                            xy=(width, bar.get_y() + bar.get_height() / 2),
                            xytext=(4, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=7.8, fontweight="bold", color="#1E293B")

    ax.set_yticks(y)
    ax.set_yticklabels([c[1] for c in clauses], fontsize=10.5, fontweight="semibold")
    ax.set_xlim(0, 1.05)
    
    apply_academic_styling(
        ax,
        title="Component Matching F1 per SQL Clause (Macro-Average Over Relevant Queries)",
        xlabel="Macro-Average F1 Score (Queries with Clause in Gold or Predicted SQL, 0.0 to 1.0)",
        ylabel="SQL Clause Component",
        grid_axis="x"
    )

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
              fontsize=9.5, loc="lower right", ncol=1)

    plt.tight_layout()
    return save_figure(fig, out_dir, "04_sql_clause_component_f1", dpi=dpi, export_format=fmt)


def plot_05_latency_efficiency_analysis(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 5: Efisiensi & Trade-off Waktu Inferensi (Dual Panel Publication Figure).
      - Panel A (Kiri): Distribusi Total Runtime (Mean, Median, & Rentang Interkuartil / Boxplot).
      - Panel B (Kanan): Frontier Trade-off Efisiensi vs Akurasi (Akurasi EX vs Rata-rata Latensi).
    """
    detail_df = loader.detail_df
    summary_df = loader.summary_df
    if detail_df is None or summary_df is None:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1, 1]})

    # --- PANEL A: Distribusi Waktu Eksekusi (Boxplot + Mean Markers) ---
    data_latency = [detail_df[detail_df["mode"] == m]["runtime_s"].dropna().values for m in MODE_ORDER]
    
    bplot = ax1.boxplot(
        data_latency,
        patch_artist=True,
        labels=[MODE_SHORT_LABELS[m] for m in MODE_ORDER],
        widths=0.45,
        medianprops=dict(color="#DC2626", linewidth=1.8),
        whiskerprops=dict(color="#475569", linewidth=1.2),
        capprops=dict(color="#475569", linewidth=1.2),
        flierprops=dict(marker="o", markerfacecolor="#94A3B8", markersize=4, alpha=0.6, markeredgecolor="none"),
        zorder=3
    )

    for patch, mode in zip(bplot["boxes"], MODE_ORDER):
        patch.set_facecolor(MODE_PALETTE[mode])
        patch.set_alpha(0.75)
        patch.set_edgecolor("#1E293B")
        patch.set_linewidth(1.0)

    # Tambahkan titik mean
    means = [np.mean(d) if len(d) > 0 else 0 for d in data_latency]
    ax1.plot(range(1, len(MODE_ORDER) + 1), means, marker="D", color="#0F172A", linestyle="",
             markersize=6, label="Mean Runtime", zorder=4)

    for idx, (m_val, med_val, d_arr) in enumerate(zip(means, [np.median(d) for d in data_latency], data_latency)):
        q75 = np.percentile(d_arr, 75) if len(d_arr) > 0 else 0
        ax1.annotate(f"μ = {m_val:.1f}s\nmed = {med_val:.1f}s",
                     xy=(idx + 1, q75),
                     xytext=(0, 24), textcoords="offset points",
                     ha="center", fontsize=8.0, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.92))

    apply_academic_styling(
        ax1,
        title="(a) Total Inference Latency Distribution",
        xlabel="Ablation Configuration",
        ylabel="Total Latency per Query (Seconds)",
        grid_axis="y"
    )
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    # --- PANEL B: Pareto Frontier (Accuracy vs Efficiency) ---
    overall_df = summary_df[summary_df["difficulty"].str.upper() == "ALL"]
    if overall_df.empty:
        overall_df = summary_df.groupby("mode").tail(1)

    pareto_offsets = {
        "only_splade": (0, 16),
        "baseline":    (32, 10),
        "qd_splade":   (30, 10),
        "only_qd":     (0, -22),
    }

    for mode in MODE_ORDER:
        row = overall_df[overall_df["mode"] == mode]
        if row.empty:
            continue
        ex = row.iloc[0]["ex_rate"] * 100
        time_s = row.iloc[0]["avg_runtime_s"]
        color = MODE_PALETTE.get(mode, "#333333")
        label = MODE_SHORT_LABELS.get(mode, mode)

        ax2.scatter(time_s, ex, s=180, color=color, edgecolor="#0F172A", linewidth=1.5, zorder=4)
        
        ox, oy = pareto_offsets.get(mode, (0, 12))
        ax2.annotate(f"{label}\n({time_s:.1f}s, {ex:.1f}%)",
                     xy=(time_s, ex),
                     xytext=(ox, oy), textcoords="offset points",
                     ha="center", fontsize=8.8, fontweight="bold", color="#0F172A",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.9))

    # Arah panah "Better" (Higher Accuracy & Lower Latency)
    ax2.annotate("Optimal Trade-off\n(Fast & High Accuracy)",
                 xy=(55, 49), xytext=(80, 51),
                 arrowprops=dict(facecolor="#10B981", edgecolor="#059669", shrink=0.08, width=1.5, headwidth=6),
                 fontsize=8.5, color="#047857", fontweight="semibold")

    ax2.set_xlim(30, 160)
    ax2.set_ylim(35, 53)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    
    apply_academic_styling(
        ax2,
        title="(b) Accuracy vs Latency Trade-off (Pareto Frontier)",
        xlabel="Mean Inference Latency (Seconds)",
        ylabel="Execution Accuracy (%)",
        grid_axis="both"
    )

    plt.tight_layout()
    return save_figure(fig, out_dir, "05_latency_efficiency_analysis", dpi=dpi, export_format=fmt)


def plot_06_latency_component_breakdown(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 6: Dekomposisi Tahapan Waktu Inferensi (Pipeline Stage Latency Breakdown).
    Menunjukkan kontribusi SPLADE, CoT Reasoning, dan SQL Generation terhadap total waktu.
    """
    detail_df = loader.detail_df
    if detail_df is None:
        return []

    stages = ["SPLADE Retrieval", "CoT Reasoning", "SQL Generation & Validation"]
    colors = ["#38BDF8", "#F59E0B", "#6366F1"]  # Sky, Amber, Indigo

    splade_means = []
    reason_means = []
    sql_gen_means = []

    for mode in MODE_ORDER:
        sub = detail_df[detail_df["mode"] == mode]
        splade_means.append(sub["splade_latency_s"].mean() if "splade_latency_s" in sub else 0.0)
        reason_means.append(sub["reasoning_latency_s"].mean() if "reasoning_latency_s" in sub else 0.0)
        sql_gen_means.append(sub["sql_gen_latency_s"].mean() if "sql_gen_latency_s" in sub else 0.0)

    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    x = np.arange(len(MODE_ORDER))
    bar_width = 0.48

    p1 = ax.bar(x, splade_means, width=bar_width, label=stages[0], color=colors[0],
                edgecolor="#1E293B", linewidth=0.6, zorder=3)
    p2 = ax.bar(x, reason_means, width=bar_width, bottom=splade_means, label=stages[1], color=colors[1],
                edgecolor="#1E293B", linewidth=0.6, zorder=3)
    
    bottom_sql = np.array(splade_means) + np.array(reason_means)
    p3 = ax.bar(x, sql_gen_means, width=bar_width, bottom=bottom_sql, label=stages[2], color=colors[2],
                edgecolor="#1E293B", linewidth=0.6, zorder=3)

    # Anotasi total waktu di atas setiap bar
    totals = np.array(splade_means) + np.array(reason_means) + np.array(sql_gen_means)
    for idx, total in enumerate(totals):
        ax.annotate(f"Total: {total:.1f}s",
                    xy=(idx, total),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")

    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABELS[m].split("(")[0].strip() for m in MODE_ORDER], fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 150)
    
    apply_academic_styling(
        ax,
        title="Deconstructed Pipeline Latency Breakdown by Architecture Stage",
        xlabel="Model Architecture Configuration",
        ylabel="Stage Duration (Seconds)",
        grid_axis="y"
    )

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
              fontsize=9.5, loc="upper left")

    plt.tight_layout()
    return save_figure(fig, out_dir, "06_latency_component_breakdown", dpi=dpi, export_format=fmt)


def plot_07_error_taxonomy_analysis(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 7: Analisis Taksonomi Kesalahan (Error Taxonomy Root Cause Distribution).
    Memetakan akar penyebab kegagalan kueri lintas modus (Syntax Crash, Result Mismatch, Clause Errors).
    """
    error_counts = loader.error_counts
    if not error_counts:
        print("[SKIP] Chart 7: error_counts tidak ditemukan.")
        return []

    error_keys = [
        ("EXEC_CRASH", "Execution / Syntax Crash"),
        ("RESULT_MISMATCH", "Semantic Result Mismatch"),
        ("WRONG_SELECT", "Incorrect SELECT Clause"),
        ("WRONG_GROUP", "Incorrect GROUP BY Clause"),
        ("WRONG_WHERE", "Incorrect WHERE Clause"),
        ("WRONG_ORDER", "Incorrect ORDER BY Clause"),
        ("MISSING_JOIN", "Missing Table JOIN"),
        ("DECOMP_FAIL", "Decomposition Failure (CoT)"),
    ]

    # Hitung total kemunculan tiap error untuk pengurutan Pareto (tertinggi di atas pada barh)
    total_per_err = {k[0]: sum(error_counts.get(m, {}).get(k[0], 0) for m in MODE_ORDER) for k in error_keys}
    error_keys.sort(key=lambda k: total_per_err.get(k[0], 0), reverse=False)

    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    y = np.arange(len(error_keys))
    total_modes = len(MODE_ORDER)
    bar_height = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_height, (total_modes - 1) / 2 * bar_height, total_modes)

    for i, mode in enumerate(MODE_ORDER):
        m_counts = error_counts.get(mode, {})
        vals = [m_counts.get(k[0], 0) for k in error_keys]
        color = MODE_PALETTE.get(mode, "#333333")
        label = MODE_LABELS.get(mode, mode)

        bars = ax.barh(y + offsets[i], vals, height=bar_height, label=label, color=color,
                       edgecolor="#1E293B", linewidth=0.6, zorder=3)

        for bar in bars:
            width = bar.get_width()
            if width > 0:
                ax.annotate(f"{int(width)}",
                            xy=(width, bar.get_y() + bar.get_height() / 2),
                            xytext=(4, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=7.8, fontweight="bold", color="#1E293B")

    ax.set_yticks(y)
    ax.set_yticklabels([k[1] for k in error_keys], fontsize=10, fontweight="semibold")
    ax.set_xlim(0, 52)
    
    apply_academic_styling(
        ax,
        title="Comparative Error Taxonomy & Failure Mode Distribution",
        xlabel="Failure Occurrence Count (Queries)",
        ylabel="Taxonomy Category",
        grid_axis="x"
    )

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
              fontsize=9.2, loc="lower right", ncol=2)

    plt.tight_layout()
    return save_figure(fig, out_dir, "07_error_taxonomy_analysis", dpi=dpi, export_format=fmt)


def plot_08_query_structural_complexity(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 8: Ketahanan Model Berdasarkan Kompleksitas Struktural SQL (Multi-Panel).
      - Subplot A: Kueri Single Table vs Multi-Table JOIN (`gold_is_join`)
      - Subplot B: Kueri Flat vs Subquery / Nested Query (`gold_is_subquery`)
      - Subplot C: Kueri Tanpa vs Dengan Agregasi (`gold_has_agg`)
    """
    detail_df = loader.detail_df
    if detail_df is None:
        return []

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=True)
    features = [
        ("gold_is_join", ["Single-Table", "Multi-Table JOIN"], "(a) Table Join Impact"),
        ("gold_is_subquery", ["Flat Query", "Nested / Subquery"], "(b) Subquery Nesting Impact"),
        ("gold_has_agg", ["No Aggregation", "With Aggregation"], "(c) Aggregation Operator Impact"),
    ]

    total_modes = len(MODE_ORDER)
    bar_width = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_width, (total_modes - 1) / 2 * bar_width, total_modes)

    for ax_idx, (col_name, labels, title) in enumerate(features):
        ax = axes[ax_idx]
        x = np.arange(2)

        for i, mode in enumerate(MODE_ORDER):
            sub = detail_df[detail_df["mode"] == mode]
            vals = []
            for val in [0, 1]:
                f_sub = sub[sub[col_name] == val]
                ex_rate = f_sub["execution_match"].mean() * 100 if len(f_sub) > 0 else 0.0
                vals.append(ex_rate)

            color = MODE_PALETTE.get(mode, "#333333")
            bars = ax.bar(x + offsets[i], vals, width=bar_width,
                          label=MODE_SHORT_LABELS[mode] if ax_idx == 0 else "",
                          color=color, edgecolor="#1E293B", linewidth=0.6, zorder=3)

            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.annotate(f"{height:.0f}%",
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")

        ax.set_xticks(x)
        # Hitung jumlah N untuk tiap kelompok
        n_0 = (detail_df[detail_df["mode"] == "baseline"][col_name] == 0).sum()
        n_1 = (detail_df[detail_df["mode"] == "baseline"][col_name] == 1).sum()
        ax.set_xticklabels([f"{labels[0]}\n(N={n_0})", f"{labels[1]}\n(N={n_1})"], fontsize=9.5, fontweight="semibold")
        
        apply_academic_styling(
            ax,
            title=title,
            ylabel="Execution Accuracy (%)" if ax_idx == 0 else "",
            grid_axis="y"
        )

    axes[0].set_ylim(0, 80)
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
    
    # Legend bersama di atas tengah
    fig.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, facecolor=MODE_PALETTE[m], edgecolor="#1E293B") for m in MODE_ORDER],
        labels=[MODE_LABELS[m] for m in MODE_ORDER],
        loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5
    )

    plt.tight_layout()
    return save_figure(fig, out_dir, "08_query_structural_complexity", dpi=dpi, export_format=fmt)


def plot_09_comprehensive_evaluation_dashboard(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 9: Master 4-in-1 Executive Summary Dashboard.
    Menggabungkan 4 visualisasi inti dalam satu grid 2x2 publication-ready figure:
      - (A) Overall Core Benchmark Metrics
      - (B) Execution Accuracy per Difficulty Tier
      - (C) SQL Clause Component F1 Radar/Bar
      - (D) Accuracy vs Runtime Pareto Frontier
    """
    df = loader.summary_df
    if df is None:
        return []

    overall_df = df[df["difficulty"].str.upper() == "ALL"]
    if overall_df.empty:
        overall_df = df.groupby("mode").tail(1)

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.5))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    total_modes = len(MODE_ORDER)
    bar_width = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_width, (total_modes - 1) / 2 * bar_width, total_modes)

    # --- SUBPLOT A: Overall Core Metrics ---
    metrics = [
        ("ex_rate", "Execution\nAccuracy"),
        ("em_rate", "Exact Set\nMatch"),
        ("micro_f1", "Component\nMicro-F1"),
        ("schema_rate", "Schema\nValidity"),
    ]
    x_a = np.arange(len(metrics))
    for i, mode in enumerate(MODE_ORDER):
        row = overall_df[overall_df["mode"] == mode]
        vals = [row.iloc[0][col] * 100 for col, _ in metrics] if not row.empty else [0] * len(metrics)
        bars = ax_a.bar(x_a + offsets[i], vals, width=bar_width, color=MODE_PALETTE[mode],
                        label=MODE_SHORT_LABELS[mode], edgecolor="#1E293B", linewidth=0.6, zorder=3)
        for b in bars:
            h = b.get_height()
            ax_a.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h),
                          xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                          fontsize=7.2, fontweight="bold")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([m[1] for m in metrics], fontsize=9.2, fontweight="semibold")
    ax_a.set_ylim(0, 95)
    ax_a.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax_a, title="(A) Primary Benchmark Performance (N = 100)", ylabel="Metric Score (%)")
    ax_a.legend(loc="upper right", fontsize=8.5, ncol=2)

    # --- SUBPLOT B: Difficulty Tier Breakdown ---
    x_b = np.arange(len(DIFFICULTY_ORDER))
    for i, mode in enumerate(MODE_ORDER):
        vals = []
        for diff in DIFFICULTY_ORDER:
            r = df[(df["mode"] == mode) & (df["difficulty"] == diff)]
            vals.append(r.iloc[0]["ex_rate"] * 100 if not r.empty else 0.0)
        bars = ax_b.bar(x_b + offsets[i], vals, width=bar_width, color=MODE_PALETTE[mode],
                        edgecolor="#1E293B", linewidth=0.6, zorder=3)
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax_b.annotate(f"{h:.0f}%", xy=(b.get_x() + b.get_width() / 2, h),
                              xytext=(0, 2.5), textcoords="offset points", ha="center", va="bottom",
                              fontsize=7.2, fontweight="bold")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(["Easy", "Med", "Hard", "Extra", "ALL"], fontsize=9.5, fontweight="semibold")
    ax_b.set_ylim(0, 80)
    ax_b.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax_b, title="(B) Execution Accuracy by Complexity Tier", ylabel="EX Rate (%)")

    # --- SUBPLOT C: Clause Component F1 ---
    clauses = [
        ("group_f1", "GROUP"),
        ("where_f1", "WHERE"),
        ("joinon_f1", "JOIN"),
        ("order_f1", "ORDER"),
        ("sel_f1", "SELECT"),
        ("limit_f1", "LIMIT"),
        ("table_f1", "TABLE"),
    ]
    y_c = np.arange(len(clauses))
    b_h = 0.18
    offsets_c = np.linspace(-(total_modes - 1) / 2 * b_h, (total_modes - 1) / 2 * b_h, total_modes)
    for i, mode in enumerate(MODE_ORDER):
        row = overall_df[overall_df["mode"] == mode]
        vals = [row.iloc[0][col] if not row.empty else 0.0 for col, _ in clauses]
        ax_c.barh(y_c + offsets_c[i], vals, height=b_h, color=MODE_PALETTE[mode],
                  edgecolor="#1E293B", linewidth=0.6, zorder=3)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([c[1] for c in clauses], fontsize=9.2, fontweight="semibold")
    ax_c.set_xlim(0, 1.05)
    apply_academic_styling(ax_c, title="(C) Fine-Grained SQL Clause Component F1", xlabel="Macro F1 Score", grid_axis="x")

    # --- SUBPLOT D: Pareto Frontier ---
    pareto_offsets = {
        "only_splade": (0, 14),
        "baseline":    (28, 10),
        "qd_splade":   (26, 10),
        "only_qd":     (0, -20),
    }
    for mode in MODE_ORDER:
        row = overall_df[overall_df["mode"] == mode]
        if row.empty:
            continue
        ex = row.iloc[0]["ex_rate"] * 100
        time_s = row.iloc[0]["avg_runtime_s"]
        ax_d.scatter(time_s, ex, s=160, color=MODE_PALETTE[mode], edgecolor="#0F172A", linewidth=1.5, zorder=4)
        ox, oy = pareto_offsets.get(mode, (0, 12))
        ax_d.annotate(f"{MODE_SHORT_LABELS[mode]}\n({time_s:.1f}s, {ex:.1f}%)",
                      xy=(time_s, ex), xytext=(ox, oy), textcoords="offset points",
                      ha="center", fontsize=8.2, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.9))
    ax_d.set_xlim(35, 155)
    ax_d.set_ylim(37, 52)
    ax_d.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax_d, title="(D) Accuracy vs Runtime Frontier", xlabel="Avg Latency (Seconds)", ylabel="EX Rate (%)", grid_axis="both")

    # Judul Master Figure Keseluruhan
    fig.suptitle("Executive Evaluation Dashboard: Hybrid Text-to-SQL Architecture Benchmark",
                 fontsize=14.5, fontweight="bold", y=0.995, color="#0F172A")

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    return save_figure(fig, out_dir, "09_comprehensive_evaluation_dashboard", dpi=dpi, export_format=fmt)


# =============================================================================
# Grafik Tambahan (10-21)
# =============================================================================
ERR_COLORS: Dict[str, str] = {
    "EXEC_CRASH": "#DC2626", "RESULT_MISMATCH": "#F59E0B", "WRONG_WHERE": "#0284C7",
    "WRONG_SELECT": "#7C3AED", "WRONG_GROUP": "#059669", "WRONG_ORDER": "#DB2777",
    "MISSING_JOIN": "#475569", "WRONG_JOIN": "#94A3B8", "WRONG_LIMIT": "#65A30D",
    "WRONG_TABLE": "#0F766E", "SCHEMA_HALLUCINATION": "#9333EA", "UNKNOWN": "#CBD5E1",
}
DIFF4 = DIFFICULTY_ORDER[:4]


def _wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _need_deep(loader: EvaluationDataLoader, num: int) -> bool:
    if not loader.deep:
        print(f"[SKIP] Chart {num}: deep_analysis tidak ada. Jalankan error_analysis_final.py dahulu.")
        return False
    return True


def _mode_legend(ax: plt.Axes, **kw: Any) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=MODE_PALETTE[m], edgecolor="#1E293B") for m in MODE_ORDER]
    ax.legend(handles, [MODE_SHORT_LABELS[m] for m in MODE_ORDER], frameon=True, facecolor="#FFFFFF",
              edgecolor="#CBD5E1", framealpha=0.95, fontsize=9, **kw)


def plot_10_ex_confidence_intervals(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 10: Execution Accuracy per mode dengan Wilson 95% CI."""
    df = loader.detail_df
    if df is None:
        return []
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for i, mode in enumerate(MODE_ORDER):
        sub = df[df["mode"] == mode]
        n = len(sub)
        if n == 0:
            continue
        k = int(sub["execution_match"].sum())
        p = k / n
        lo, hi = _wilson_ci(k, n)
        ax.bar(i, p * 100, width=0.55, color=MODE_PALETTE[mode], edgecolor="#1E293B", linewidth=0.7, zorder=3)
        ax.errorbar(i, p * 100, yerr=[[(p - lo) * 100], [(hi - p) * 100]], fmt="none",
                    ecolor="#0F172A", capsize=7, linewidth=1.7, zorder=4)
        ax.annotate(f"{p * 100:.1f}%\n95% CI [{lo * 100:.1f}, {hi * 100:.1f}]", xy=(i, hi * 100),
                    xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_xticks(range(len(MODE_ORDER)))
    ax.set_xticklabels([MODE_SHORT_LABELS[m] for m in MODE_ORDER], fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 80)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax, title="Execution Accuracy with Wilson 95% Confidence Intervals (N = 100)",
                           ylabel="Execution Accuracy (%)")
    plt.tight_layout()
    return save_figure(fig, out_dir, "10_ex_confidence_intervals", dpi=dpi, export_format=fmt)


def plot_11_heatmap_mode_difficulty(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 11: Heatmap EX rate (mode x difficulty)."""
    df = loader.detail_df
    if df is None:
        return []
    cols = DIFF4 + ["ALL"]
    mat = np.zeros((len(MODE_ORDER), len(cols)))
    txt = [[""] * len(cols) for _ in MODE_ORDER]
    for i, mode in enumerate(MODE_ORDER):
        sub_m = df[df["mode"] == mode]
        for j, d in enumerate(cols):
            sub = sub_m if d == "ALL" else sub_m[sub_m["difficulty_type"] == d]
            n = len(sub)
            k = int(sub["execution_match"].sum()) if n else 0
            mat[i, j] = k / n * 100 if n else 0
            txt[i][j] = f"{mat[i, j]:.0f}%\n({k}/{n})"
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=80, aspect="auto")
    for i in range(len(MODE_ORDER)):
        for j in range(len(cols)):
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="white" if mat[i, j] > 45 else "#0F172A")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["Easy", "Medium", "Hard", "Extra / Nested", "Overall"], fontsize=10, fontweight="semibold")
    ax.set_yticks(range(len(MODE_ORDER)))
    ax.set_yticklabels([MODE_SHORT_LABELS[m] for m in MODE_ORDER], fontsize=10, fontweight="semibold")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Execution Accuracy Heatmap: Configuration x Difficulty", fontsize=12, fontweight="bold", pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("EX Rate (%)", fontsize=9.5)
    plt.tight_layout()
    return save_figure(fig, out_dir, "11_heatmap_mode_difficulty", dpi=dpi, export_format=fmt)


def plot_12_radar_component_f1(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 12: Radar Component F1 per mode."""
    df = loader.summary_df
    if df is None:
        return []
    overall = df[df["difficulty"].str.upper() == "ALL"]
    comps = [("table_f1", "TABLE"), ("sel_f1", "SELECT"), ("joinon_f1", "JOIN ON"), ("where_f1", "WHERE"),
             ("group_f1", "GROUP BY"), ("order_f1", "ORDER BY"), ("limit_f1", "LIMIT")]
    ang = np.linspace(0, 2 * np.pi, len(comps), endpoint=False).tolist()
    ang += ang[:1]
    fig = plt.figure(figsize=(7.8, 7.4))
    ax = fig.add_subplot(111, polar=True)
    for mode in MODE_ORDER:
        row = overall[overall["mode"] == mode]
        if row.empty:
            continue
        vals = [float(row.iloc[0][c]) for c, _ in comps]
        vals += vals[:1]
        ax.plot(ang, vals, color=MODE_PALETTE[mode], linewidth=2.2, label=MODE_SHORT_LABELS[mode])
        ax.fill(ang, vals, color=MODE_PALETTE[mode], alpha=0.10)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels([l for _, l in comps], fontsize=10.5, fontweight="semibold")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color="#64748B")
    ax.set_title("SQL Clause Component F1 Profile per Configuration", fontsize=12, fontweight="bold", pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), frameon=True, fontsize=9)
    plt.tight_layout()
    return save_figure(fig, out_dir, "12_radar_component_f1", dpi=dpi, export_format=fmt)


def plot_13_paired_effects(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 13: Efek berpasangan: both correct / improvement / regression / both wrong + McNemar p."""
    if not _need_deep(loader, 13):
        return []
    pairs = loader.deep.get("paired", [])
    if not pairs:
        return []
    parts = [("both_correct", "Both correct", "#94A3B8"), ("improvement", "Improvement", "#16A34A"),
             ("regression", "Regression", "#DC2626"), ("both_wrong", "Both wrong", "#E2E8F0")]
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    y = np.arange(len(pairs))[::-1]
    for yi, p in zip(y, pairs):
        left = 0
        for key, _, col in parts:
            v = p[key]
            ax.barh(yi, v, left=left, color=col, edgecolor="#1E293B", linewidth=0.6, height=0.58, zorder=3)
            if v > 0:
                ax.text(left + v / 2, yi, str(v), ha="center", va="center", fontsize=9.5, fontweight="bold",
                        color="white" if key in ("improvement", "regression") else "#0F172A")
            left += v
        sig = "p < 0.05" if p["mcnemar_p"] < 0.05 else "n.s."
        ax.text(left + 1.5, yi, f"Net {p['net_gain']:+d} | McNemar p = {p['mcnemar_p']:.3f} ({sig})",
                va="center", fontsize=9, fontweight="semibold", color="#0F172A")
    ax.set_yticks(y)
    ax.set_yticklabels([p["title"] for p in pairs], fontsize=9.3, fontweight="semibold")
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 25, 50, 75, 100])
    apply_academic_styling(ax, title="Paired Outcome Analysis between Configurations (N = 100)",
                           xlabel="Number of Queries", grid_axis="x")
    ax.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#1E293B") for _, _, c in parts],
              [l for _, l, _ in parts], loc="lower right", ncol=2, frameon=True, fontsize=9)
    plt.tight_layout()
    return save_figure(fig, out_dir, "13_paired_effects", dpi=dpi, export_format=fmt)


def plot_14_outcome_patterns(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 14: Pola benar/salah lintas mode (UpSet-style)."""
    df = loader.detail_df
    if df is None:
        return []
    piv = df.pivot_table(index="test_id", columns="mode", values="execution_match", aggfunc="max")
    modes = [m for m in MODE_ORDER if m in piv.columns]
    piv = piv[modes].fillna(0).astype(int)
    pats = piv.apply(lambda r: tuple(int(v) for v in r.values), axis=1).value_counts().head(12)
    fig = plt.figure(figsize=(11.5, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.4], hspace=0.06)
    ax_b = fig.add_subplot(gs[0])
    ax_d = fig.add_subplot(gs[1], sharex=ax_b)
    x = np.arange(len(pats))
    colors = ["#10B981" if all(p) else "#DC2626" if not any(p) else "#4338CA" for p in pats.index]
    ax_b.bar(x, pats.values, color=colors, edgecolor="#1E293B", linewidth=0.6, width=0.62, zorder=3)
    for xi, v in zip(x, pats.values):
        ax_b.annotate(str(int(v)), xy=(xi, v), xytext=(0, 4), textcoords="offset points", ha="center",
                      fontsize=10, fontweight="bold")
    apply_academic_styling(ax_b, title="Cross-Configuration Outcome Patterns (filled dot = correct under EX)",
                           ylabel="Number of Queries")
    ax_b.tick_params(labelbottom=False)
    for j, p in enumerate(pats.index):
        filled = [i for i, v in enumerate(p) if v]
        if len(filled) > 1:
            ax_d.plot([j, j], [min(filled), max(filled)], color="#334155", linewidth=2, zorder=2)
        for i, m in enumerate(modes):
            ax_d.scatter(j, i, s=120, color=MODE_PALETTE[m] if p[i] else "#E2E8F0",
                         edgecolor="#475569", linewidth=0.8, zorder=3)
    ax_d.set_yticks(range(len(modes)))
    ax_d.set_yticklabels([MODE_SHORT_LABELS[m] for m in modes], fontsize=9.5, fontweight="semibold")
    ax_d.invert_yaxis()
    ax_d.set_xticks([])
    for s in ("top", "right", "bottom", "left"):
        ax_d.spines[s].set_visible(False)
    ax_d.set_ylim(len(modes) - 0.5, -0.5)
    return save_figure(fig, out_dir, "14_outcome_patterns", dpi=dpi, export_format=fmt)


def plot_15_splade_retrieval_analysis(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 15: (a) EX per bucket recall; (b) Retrieval- vs generation-induced failure."""
    if not _need_deep(loader, 15):
        return []
    sp = loader.deep.get("splade", {})
    modes = [m for m in ("only_splade", "qd_splade") if m in sp]
    if not modes:
        return []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    buckets = ["1.00", "0.80-0.99", "0.50-0.79", "<0.50"]
    x = np.arange(len(buckets))
    w = 0.34
    for i, m in enumerate(modes):
        vals, ns = [], []
        for b in buckets:
            g = sp[m]["buckets"][b]
            vals.append((g["rate"] or 0) * 100)
            ns.append(g["n"])
        bars = ax1.bar(x + (i - 0.5) * w, vals, width=w, color=MODE_PALETTE[m], edgecolor="#1E293B",
                       linewidth=0.6, label=MODE_SHORT_LABELS[m], zorder=3)
        for bar, v, n in zip(bars, vals, ns):
            if n > 0:
                ax1.annotate(f"{v:.0f}%\n(n={n})", xy=(bar.get_x() + bar.get_width() / 2, v),
                             xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                             fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets, fontsize=10, fontweight="semibold")
    ax1.set_ylim(0, 85)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax1, title="(a) EX by SPLADE Column-Recall Bucket", xlabel="SPLADE Column Recall",
                           ylabel="Execution Accuracy (%)")
    ax1.legend(frameon=True, fontsize=9)
    xs = np.arange(len(modes))
    retr = [sp[m]["failed_retrieval_induced"] for m in modes]
    gen = [sp[m]["failed_generation_induced"] for m in modes]
    ax2.bar(xs, retr, width=0.5, color="#DC2626", edgecolor="#1E293B", linewidth=0.6,
            label="Retrieval-induced (gold identifier missing in prompt)", zorder=3)
    ax2.bar(xs, gen, width=0.5, bottom=retr, color="#F59E0B", edgecolor="#1E293B", linewidth=0.6,
            label="Generation-induced (schema complete, SQL wrong)", zorder=3)
    for xi, r, g in zip(xs, retr, gen):
        ax2.text(xi, r / 2, f"{r}\n({r / (r + g) * 100:.0f}%)", ha="center", va="center", color="white",
                 fontweight="bold", fontsize=10)
        ax2.text(xi, r + g / 2, f"{g}\n({g / (r + g) * 100:.0f}%)", ha="center", va="center",
                 fontweight="bold", fontsize=10)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([MODE_SHORT_LABELS[m] for m in modes], fontsize=10, fontweight="semibold")
    ax2.set_ylim(0, max(r + g for r, g in zip(retr, gen)) * 1.3)
    apply_academic_styling(ax2, title="(b) Failure Attribution: Retrieval vs Generation", ylabel="Failed Queries")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")
    plt.tight_layout()
    return save_figure(fig, out_dir, "15_splade_retrieval_analysis", dpi=dpi, export_format=fmt)


def plot_16_query_decomposition_analysis(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 16: (a) steps & decomposition failure per difficulty; (b) EX by step granularity."""
    if not _need_deep(loader, 16):
        return []
    qd = loader.deep.get("qd", {})
    if "qd_splade" not in qd and "only_qd" not in qd:
        return []
    ref = "qd_splade" if "qd_splade" in qd else "only_qd"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    bd = qd[ref]["by_difficulty"]
    ds = [d for d in DIFF4 if d in bd]
    x = np.arange(len(ds))
    steps = [bd[d]["mean_steps"] or 0 for d in ds]
    fail = [(bd[d]["decomp_fail_rate"] or 0) * 100 for d in ds]
    bars = ax1.bar(x, steps, width=0.5, color="#D97706", edgecolor="#1E293B", linewidth=0.6, zorder=3,
                   label="Mean decomposition steps")
    for b, v in zip(bars, steps):
        ax1.annotate(f"{v:.2f}", xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([d.replace(" (Nested Query)", "/Nested") for d in ds], fontsize=9.5, fontweight="semibold")
    ax1.set_ylim(0, 3.5)
    apply_academic_styling(ax1, title="(a) CoT Steps and Parse Failure per Difficulty", ylabel="Mean Steps")
    ax1b = ax1.twinx()
    ax1b.plot(x, fail, color="#DC2626", marker="o", linewidth=2.2, markersize=7, label="Decomposition parse failure (%)")
    for xi, v in zip(x, fail):
        ax1b.annotate(f"{v:.0f}%", xy=(xi, v), xytext=(0, 8), textcoords="offset points", ha="center",
                      fontsize=8.8, fontweight="bold", color="#B91C1C")
    ax1b.set_ylim(0, 80)
    ax1b.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1b.spines["top"].set_visible(False)
    ax1b.set_ylabel("Parse Failure Rate (%)", fontsize=10.5, fontweight="semibold", color="#B91C1C")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=8.5)
    gran_keys = ["under", "aligned", "over"]
    gx = np.arange(3)
    modes = [m for m in ("only_qd", "qd_splade") if m in qd]
    w = 0.34
    for i, m in enumerate(modes):
        g = {k.split(" ")[0]: v for k, v in qd[m]["granularity"].items()}
        vals = [(g[k]["rate"] or 0) * 100 if k in g else 0 for k in gran_keys]
        ns = [g[k]["n"] if k in g else 0 for k in gran_keys]
        bars = ax2.bar(gx + (i - (len(modes) - 1) / 2) * w, vals, width=w, color=MODE_PALETTE[m],
                       edgecolor="#1E293B", linewidth=0.6, label=MODE_SHORT_LABELS[m], zorder=3)
        for b, v, n in zip(bars, vals, ns):
            ax2.annotate(f"{v:.0f}%\n(n={n})", xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(gx)
    ax2.set_xticklabels(["Under-decomposed\n(steps < clauses)", "Aligned\n(steps = clauses)",
                         "Over-decomposed\n(steps > clauses)"], fontsize=9.3, fontweight="semibold")
    ax2.set_ylim(0, 85)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax2, title="(b) EX vs Decomposition Granularity", ylabel="Execution Accuracy (%)")
    ax2.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    return save_figure(fig, out_dir, "16_query_decomposition_analysis", dpi=dpi, export_format=fmt)


def plot_17_primary_error_composition(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 17: Komposisi primary error (single-label) per mode."""
    if not _need_deep(loader, 17):
        return []
    ov = loader.deep.get("overview", {})
    modes = [m for m in MODE_ORDER if m in ov]
    if not modes:
        return []
    keys = [k for k in ERR_COLORS if any(ov[m]["primary_errors"].get(k, 0) for m in modes)]
    fig, ax = plt.subplots(figsize=(11.0, 5.8))
    x = np.arange(len(modes))
    bottom = np.zeros(len(modes))
    for k in keys:
        vals = np.array([ov[m]["primary_errors"].get(k, 0) for m in modes], dtype=float)
        ax.bar(x, vals, bottom=bottom, width=0.55, color=ERR_COLORS[k], edgecolor="#1E293B", linewidth=0.6,
               label=k, zorder=3)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 3:
                ax.text(xi, b + v / 2, str(int(v)), ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white" if k not in ("UNKNOWN", "WRONG_JOIN") else "#0F172A")
        bottom += vals
    for xi, t in zip(x, bottom):
        ax.annotate(f"{int(t)} failed", xy=(xi, t), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=9.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MODE_SHORT_LABELS[m] for m in modes], fontsize=10, fontweight="semibold")
    ax.set_ylim(0, max(bottom) * 1.15)
    apply_academic_styling(ax, title="Primary Failure Cause per Configuration (single label per failed query)",
                           ylabel="Failed Queries")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True, fontsize=9)
    plt.tight_layout()
    return save_figure(fig, out_dir, "17_primary_error_composition", dpi=dpi, export_format=fmt)


def plot_18_latency_ecdf(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 18: ECDF latensi per mode."""
    df = loader.detail_df
    if df is None:
        return []
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for mode in MODE_ORDER:
        v = np.sort(df[df["mode"] == mode]["runtime_s"].dropna().values)
        if len(v) == 0:
            continue
        y = np.arange(1, len(v) + 1) / len(v) * 100
        ax.step(v, y, where="post", color=MODE_PALETTE[mode], linewidth=2.2,
                label=f"{MODE_SHORT_LABELS[mode]} (median {np.median(v):.0f}s)")
        ax.axvline(np.median(v), color=MODE_PALETTE[mode], linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axhline(50, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax.set_ylim(0, 102)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax, title="Empirical CDF of Total Inference Latency",
                           xlabel="Latency per Query (Seconds)", ylabel="Cumulative Share of Queries (%)",
                           grid_axis="both")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    return save_figure(fig, out_dir, "18_latency_ecdf", dpi=dpi, export_format=fmt)


def plot_19_complexity_degradation(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 19: EX vs jumlah JOIN dan jumlah klausa gold SQL."""
    if not _need_deep(loader, 19):
        return []
    cx = loader.deep.get("complexity", {})
    modes = [m for m in MODE_ORDER if m in cx]
    if not modes:
        return []
    dims = [("joins", "(a) EX vs Number of JOINs in Gold SQL"),
            ("clauses", "(b) EX vs Number of SQL Clauses in Gold SQL")]
    order = loader.deep.get("complexity_order", {})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    w = 0.19
    for ax, (dim, title) in zip(axes, dims):
        labs = order.get(dim, list(cx[modes[0]][dim].keys()))
        x = np.arange(len(labs))
        for i, m in enumerate(modes):
            vals = [(cx[m][dim][l]["rate"] or 0) * 100 for l in labs]
            bars = ax.bar(x + (i - (len(modes) - 1) / 2) * w, vals, width=w, color=MODE_PALETTE[m],
                          edgecolor="#1E293B", linewidth=0.6, zorder=3)
            for b, v in zip(bars, vals):
                ax.annotate(f"{v:.0f}", xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 2.5),
                            textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold")
        ns = [cx[modes[0]][dim][l]["n"] for l in labs]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{l}\n(N={n})" for l, n in zip(labs, ns)], fontsize=9.5, fontweight="semibold")
        ax.set_ylim(0, 95)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        apply_academic_styling(ax, title=title, ylabel="Execution Accuracy (%)" if dim == "joins" else "")
    _mode_legend(axes[0], loc="upper right")
    plt.tight_layout()
    return save_figure(fig, out_dir, "19_complexity_degradation", dpi=dpi, export_format=fmt)


def plot_20_delta_vs_baseline(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 20: Selisih EX (percentage points) tiap mode terhadap baseline per difficulty."""
    df = loader.summary_df
    if df is None:
        return []
    cols = DIFF4 + ["ALL"]

    def ex(mode: str, d: str) -> float:
        r = df[(df["mode"] == mode) & (df["difficulty"] == d)]
        return float(r.iloc[0]["ex_rate"]) * 100 if not r.empty else 0.0

    others = [m for m in MODE_ORDER if m != "baseline"]
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    x = np.arange(len(cols))
    w = 0.25
    for i, m in enumerate(others):
        vals = [ex(m, d) - ex("baseline", d) for d in cols]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=MODE_PALETTE[m], edgecolor="#1E293B",
                      linewidth=0.6, label=MODE_SHORT_LABELS[m], zorder=3)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:+.0f}", xy=(b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3 if v >= 0 else -11), textcoords="offset points", ha="center",
                        fontsize=8.5, fontweight="bold")
    ax.axhline(0, color="#0F172A", linewidth=1.2, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Easy", "Medium", "Hard", "Extra / Nested", "Overall"], fontsize=10, fontweight="semibold")
    apply_academic_styling(ax, title="Execution Accuracy Change Relative to Baseline (percentage points)",
                           ylabel="Delta EX vs Baseline (pp)")
    ax.legend(frameon=True, fontsize=9.5, loc="best")
    plt.tight_layout()
    return save_figure(fig, out_dir, "20_delta_vs_baseline", dpi=dpi, export_format=fmt)


def plot_21_hard_case_profile(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 21: Profil hard cases (gagal di semua mode)."""
    if not _need_deep(loader, 21):
        return []
    h = loader.deep.get("hard")
    if not h or not h.get("n"):
        return []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    bd = h["by_difficulty"]
    ds = [d for d in DIFF4 if d in bd]
    vals = [bd[d] for d in ds]
    colors = ["#10B981", "#F59E0B", "#DC2626", "#7C3AED"]
    bars = ax1.bar(range(len(ds)), vals, width=0.55, color=colors[:len(ds)], edgecolor="#1E293B", linewidth=0.6, zorder=3)
    for b, v in zip(bars, vals):
        ax1.annotate(f"{v}\n({v / 25 * 100:.0f}% of tier)", xy=(b.get_x() + b.get_width() / 2, v),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(range(len(ds)))
    ax1.set_xticklabels([d.replace(" (Nested Query)", "/Nested") for d in ds], fontsize=9.8, fontweight="semibold")
    ax1.set_ylim(0, max(vals) * 1.3)
    apply_academic_styling(ax1, title=f"(a) Hard Cases by Difficulty (N = {h['n']}, failed in all modes)",
                           ylabel="Queries")
    pe = h.get("primary_error_dist_last_mode", {})
    keys = list(pe.keys())[::-1]
    ax2.barh(range(len(keys)), [pe[k] for k in keys], color=[ERR_COLORS.get(k, "#94A3B8") for k in keys],
             edgecolor="#1E293B", linewidth=0.6, height=0.55, zorder=3)
    for i, k in enumerate(keys):
        ax2.annotate(str(pe[k]), xy=(pe[k], i), xytext=(4, 0), textcoords="offset points", va="center",
                     fontsize=9.5, fontweight="bold")
    ax2.set_yticks(range(len(keys)))
    ax2.set_yticklabels(keys, fontsize=9.5, fontweight="semibold")
    ax2.set_xlim(0, max(pe.values()) * 1.2 if pe else 1)
    apply_academic_styling(ax2, title="(b) Primary Error of Hard Cases (full pipeline)",
                           xlabel="Queries", grid_axis="x")
    jh, ja = h.get("join_share_hard"), h.get("join_share_all")
    if jh is not None and ja is not None:
        fig.text(0.5, -0.02, f"JOIN share: hard cases {jh * 100:.0f}% vs all queries {ja * 100:.0f}%  |  "
                 f"mean clauses: {h['mean_clauses_hard']:.2f} vs {h['mean_clauses_all']:.2f}",
                 ha="center", fontsize=9.5, fontstyle="italic", color="#334155")
    plt.tight_layout()
    return save_figure(fig, out_dir, "21_hard_case_profile", dpi=dpi, export_format=fmt)


def plot_22_error_distribution_heatmap(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 22: Heatmap distribusi kesalahan SQL (jenis error x konfigurasi)."""
    ec = loader.error_counts
    if not ec:
        print("[SKIP] Chart 22: error_counts tidak ditemukan.")
        return []
    keys = [
        ("EXEC_CRASH", "Execution Crash"), ("RESULT_MISMATCH", "Result Mismatch"),
        ("WRONG_SELECT", "Wrong SELECT"), ("WRONG_WHERE", "Wrong WHERE"),
        ("WRONG_GROUP", "Wrong GROUP BY"), ("WRONG_ORDER", "Wrong ORDER BY"),
        ("MISSING_JOIN", "Missing JOIN"), ("WRONG_JOIN", "Wrong JOIN"),
        ("WRONG_LIMIT", "Wrong LIMIT"), ("DECOMP_FAIL", "Decomposition Failure"),
    ]
    modes = [m for m in MODE_ORDER if m in ec]
    keys = [(k, l) for k, l in keys if any(ec[m].get(k, 0) for m in modes)]
    if not modes or not keys:
        return []
    mat = np.array([[ec[m].get(k, 0) for m in modes] for k, _ in keys], dtype=float)
    order = np.argsort(-mat.sum(axis=1))
    mat = mat[order]
    keys = [keys[i] for i in order]
    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(keys) + 2.4))
    im = ax.imshow(mat, cmap="OrRd", aspect="auto", vmin=0)
    vmax = mat.max() if mat.max() > 0 else 1
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=10.5, fontweight="bold",
                    color="white" if mat[i, j] > 0.6 * vmax else "#0F172A")
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels([MODE_SHORT_LABELS[m] for m in modes], fontsize=10, fontweight="semibold")
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([l for _, l in keys], fontsize=10, fontweight="semibold")
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(modes), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(keys), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("SQL Error Distribution Heatmap: Error Type x Configuration", fontsize=12, fontweight="bold", pad=34)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Occurrences (queries)", fontsize=9.5)
    plt.tight_layout()
    return save_figure(fig, out_dir, "22_error_distribution_heatmap", dpi=dpi, export_format=fmt)


def plot_23_ex_difficulty_line_markers(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 23: Line chart bermarker Execution Accuracy berdasarkan tingkat kesulitan kueri operasional."""
    df = loader.summary_df
    if df is None:
        return []
    markers = {"baseline": "o", "only_splade": "s", "only_qd": "^", "qd_splade": "D"}
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    x = np.arange(len(DIFF4))
    all_vals: Dict[str, List[float]] = {}
    for mode in MODE_ORDER:
        vals = []
        for d in DIFF4:
            r = df[(df["mode"] == mode) & (df["difficulty"] == d)]
            vals.append(r.iloc[0]["ex_rate"] * 100 if not r.empty else np.nan)
        all_vals[mode] = vals
        ax.plot(x, vals, color=MODE_PALETTE[mode], marker=markers[mode], markersize=9, linewidth=2.3,
                markeredgecolor="#0F172A", markeredgewidth=1.0, label=MODE_LABELS[mode], zorder=3 + (mode == "qd_splade"))

    # Tampilkan label nilai tanpa tumpang tindih pada setiap kategori kesulitan
    for xi in range(len(DIFF4)):
        pts = sorted(
            [(m, all_vals[m][xi]) for m in MODE_ORDER if not np.isnan(all_vals[m][xi])],
            key=lambda kv: kv[1],
        )
        # Susun offset horizontal/vertikal berdasarkan urutan tinggi nilai pada kategori xi
        n_pts = len(pts)
        slot_offsets = {
            1: [(0, 10)],
            2: [(0, -16), (0, 10)],
            3: [(0, -16), (-18, 0), (0, 10)],
            4: [(0, -16), (-20, -3), (20, 2), (0, 11)],
        }.get(n_pts, [(0, 10)] * n_pts)
        for (m, v), (dx, dy) in zip(pts, slot_offsets):
            ax.annotate(f"{v:.0f}%", xy=(xi, v), xytext=(dx, dy), textcoords="offset points", ha="center", va="center",
                        fontsize=8.2, fontweight="bold", color=MODE_PALETTE[m])

    ax.set_xticks(x)
    ax.set_xticklabels(["Easy\n(N=25)", "Medium\n(N=25)", "Hard\n(N=25)", "Extra / Nested\n(N=25)"],
                       fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.3, len(DIFF4) - 0.7)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(ax, title="Execution Accuracy by Operational Query Difficulty (Trend)",
                           xlabel="Operational Query Difficulty Category", ylabel="Execution Accuracy (%)", grid_axis="both")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=9, loc="upper right")
    plt.tight_layout()
    return save_figure(fig, out_dir, "23_ex_difficulty_line_markers", dpi=dpi, export_format=fmt)


def plot_24_clause_f1_dot_plot(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 24: Horizontal dot plot (Cleveland) Component Matching F1 per klausa SQL (rata-rata makro)."""
    df = loader.summary_df
    if df is None:
        return []
    overall = df[df["difficulty"].str.upper() == "ALL"]
    if overall.empty:
        overall = df.groupby("mode").tail(1)
    clauses = [("table_f1", "TABLE"), ("limit_f1", "LIMIT"), ("sel_f1", "SELECT"), ("order_f1", "ORDER BY"),
               ("joinon_f1", "JOIN / ON"), ("where_f1", "WHERE"), ("group_f1", "GROUP BY")]
    avg = [overall[c].mean() for c, _ in clauses]
    clauses = [clauses[i] for i in np.argsort(avg)]  # terendah di bawah
    markers = {"baseline": "o", "only_splade": "s", "only_qd": "^", "qd_splade": "D"}
    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    y = np.arange(len(clauses))
    for yi, (c, _) in zip(y, clauses):
        vs = [float(overall[overall["mode"] == m].iloc[0][c]) for m in MODE_ORDER if not overall[overall["mode"] == m].empty]
        if vs:
            ax.hlines(yi, min(vs), max(vs), color="#CBD5E1", linewidth=3, zorder=2)
    for mode in MODE_ORDER:
        row = overall[overall["mode"] == mode]
        if row.empty:
            continue
        vals = [float(row.iloc[0][c]) for c, _ in clauses]
        ax.scatter(vals, y, s=120, color=MODE_PALETTE[mode], marker=markers[mode], edgecolor="#0F172A",
                   linewidth=1.0, label=MODE_LABELS[mode], zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in clauses], fontsize=10.5, fontweight="semibold")
    ax.set_xlim(0, 1.05)
    apply_academic_styling(
        ax,
        title="Component Matching F1 per SQL Clause (Macro-Average Dot Plot)",
        xlabel="Macro-Average F1 Score (Queries with Clause in Gold or Predicted SQL, 0.0 - 1.0)",
        ylabel="SQL Clause",
        grid_axis="both",
    )
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=9, loc="lower left")
    plt.tight_layout()
    return save_figure(fig, out_dir, "24_clause_f1_dot_plot", dpi=dpi, export_format=fmt)


def _compute_executability_by_difficulty(detail_df: pd.DataFrame) -> Dict[Tuple[str, str], float]:
    """Hitung persentase keberhasilan eksekusi PostgreSQL (pred_sql_exec_ok) per mode dan difficulty."""
    df = detail_df.copy()
    df["_exec_ok"] = df["pred_sql_exec_ok"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    rates: Dict[Tuple[str, str], float] = {}
    for mode in MODE_ORDER:
        sub_m = df[df["mode"] == mode]
        for diff in DIFFICULTY_ORDER:
            sub = sub_m if diff == "ALL" else sub_m[sub_m["difficulty_type"] == diff]
            rates[(mode, diff)] = float(sub["_exec_ok"].mean() * 100.0) if len(sub) > 0 else 0.0
    return rates


def plot_25_executability_by_difficulty(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """Grafik 25: Keberhasilan Eksekusi (Executability / pred_sql_exec_ok) per tingkat kesulitan kueri."""
    detail_df = loader.detail_df
    if detail_df is None or "pred_sql_exec_ok" not in detail_df.columns:
        print("[SKIP] Chart 25: pred_sql_exec_ok tidak tersedia pada detail_df.")
        return []

    exec_rates = _compute_executability_by_difficulty(detail_df)
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    x = np.arange(len(DIFFICULTY_ORDER))
    total_modes = len(MODE_ORDER)
    bar_width = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_width, (total_modes - 1) / 2 * bar_width, total_modes)

    for i, mode in enumerate(MODE_ORDER):
        vals = [exec_rates.get((mode, diff), 0.0) for diff in DIFFICULTY_ORDER]
        bars = ax.bar(x + offsets[i], vals, width=bar_width, label=MODE_LABELS.get(mode, mode),
                      color=MODE_PALETTE.get(mode, "#333333"), edgecolor="#1E293B", linewidth=0.6, zorder=3)
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f"{height:.0f}%",
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels([DIFFICULTY_DISPLAY.get(d, d) for d in DIFFICULTY_ORDER], fontsize=10, fontweight="semibold")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    apply_academic_styling(
        ax,
        title="Execution Success Rate (Executability) by Operational Query Difficulty",
        xlabel="Operational Query Difficulty Category & Sample Size",
        ylabel="Execution Success Rate (%)",
        grid_axis="y"
    )
    ax.set_title("Execution Success Rate (Executability) by Operational Query Difficulty",
                 fontsize=12.5, fontweight="bold", pad=38, color="#0F172A")
    ax.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax.text(3.55, 96, "Cumulative\nBenchmark", fontsize=8.5, color="#64748B", fontstyle="italic")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95,
              fontsize=9.2, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4)

    plt.tight_layout()
    return save_figure(fig, out_dir, "25_executability_by_difficulty", dpi=dpi, export_format=fmt)


def plot_26_ex_and_executability_by_difficulty(loader: EvaluationDataLoader, out_dir: Path, dpi: int, fmt: str) -> List[Path]:
    """
    Grafik 26 (Gambar 4 Publikasi): Dua panel (a) Execution Accuracy (EX) dan
    (b) Keberhasilan Eksekusi (Executability) berdasarkan tingkat kesulitan kueri operasional.
    Legenda bersama diletakkan di atas panel (a) agar tidak menutupi batang data mana pun.
    """
    summary_df = loader.summary_df
    detail_df = loader.detail_df
    if summary_df is None or detail_df is None or "pred_sql_exec_ok" not in detail_df.columns:
        print("[SKIP] Chart 26: summary_df atau pred_sql_exec_ok tidak tersedia.")
        return []

    exec_rates = _compute_executability_by_difficulty(detail_df)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 10.8), gridspec_kw={"hspace": 0.36})
    x = np.arange(len(DIFFICULTY_ORDER))
    total_modes = len(MODE_ORDER)
    bar_width = 0.18
    offsets = np.linspace(-(total_modes - 1) / 2 * bar_width, (total_modes - 1) / 2 * bar_width, total_modes)
    xtick_labels = [DIFFICULTY_DISPLAY.get(d, d) for d in DIFFICULTY_ORDER]

    # --- Panel (a): Execution Accuracy (EX) ---
    for i, mode in enumerate(MODE_ORDER):
        vals = []
        for diff in DIFFICULTY_ORDER:
            row = summary_df[(summary_df["mode"] == mode) & (summary_df["difficulty"] == diff)]
            vals.append(float(row.iloc[0]["ex_rate"]) * 100.0 if not row.empty else 0.0)
        bars = ax1.bar(x + offsets[i], vals, width=bar_width, label=MODE_LABELS.get(mode, mode),
                       color=MODE_PALETTE.get(mode, "#333333"), edgecolor="#1E293B", linewidth=0.6, zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.0f}%",
                         xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3.5), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E293B")

    ax1.set_xticks(x)
    ax1.set_xticklabels(xtick_labels, fontsize=10, fontweight="semibold")
    ax1.set_ylim(0, 82)
    ax1.set_yticks(range(0, 81, 20))
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(
        ax1,
        title="(a) Execution Accuracy (EX) by Operational Query Difficulty",
        xlabel="",
        ylabel="Execution Accuracy (%)",
        grid_axis="y"
    )
    ax1.set_title("(a) Execution Accuracy (EX) by Operational Query Difficulty",
                  fontsize=12.2, fontweight="bold", pad=12, color="#0F172A")
    ax1.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(3.55, 68, "Cumulative\nBenchmark", fontsize=8.5, color="#64748B", fontstyle="italic")

    # --- Panel (b): Keberhasilan Eksekusi (Executability) ---
    for i, mode in enumerate(MODE_ORDER):
        vals = [exec_rates.get((mode, diff), 0.0) for diff in DIFFICULTY_ORDER]
        bars = ax2.bar(x + offsets[i], vals, width=bar_width,
                       color=MODE_PALETTE.get(mode, "#333333"), edgecolor="#1E293B", linewidth=0.6, zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.0f}%",
                         xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3.5), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E293B")

    ax2.set_xticks(x)
    ax2.set_xticklabels(xtick_labels, fontsize=10, fontweight="semibold")
    ax2.set_ylim(0, 108)
    ax2.set_yticks(range(0, 101, 20))
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    apply_academic_styling(
        ax2,
        title="(b) Execution Success Rate (Executability) by Operational Query Difficulty",
        xlabel="Operational Query Difficulty Category & Sample Size",
        ylabel="Execution Success Rate (%)",
        grid_axis="y"
    )
    ax2.set_title("(b) Execution Success Rate (Executability) by Operational Query Difficulty",
                  fontsize=12.2, fontweight="bold", pad=12, color="#0F172A")
    ax2.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.2, zorder=1)
    ax2.text(3.55, 92, "Cumulative\nBenchmark", fontsize=8.5, color="#64748B", fontstyle="italic")

    # Legenda bersama di bagian paling atas agar tidak menutupi batang data mana pun
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
        framealpha=0.98, fontsize=9.8
    )

    fig.subplots_adjust(top=0.89, bottom=0.07, left=0.08, right=0.98, hspace=0.34)
    return save_figure(fig, out_dir, "26_ex_and_executability_by_difficulty", dpi=dpi, export_format=fmt)


# =============================================================================
# CLI & Eksekusi Utama
# =============================================================================
ALL_PLOTS = {
    1: ("Overall Benchmark Metrics", plot_01_overall_benchmark_metrics),
    2: ("Execution Accuracy by Difficulty", plot_02_execution_accuracy_by_difficulty),
    3: ("Exact Match by Difficulty", plot_03_exact_match_by_difficulty),
    4: ("SQL Clause Component F1", plot_04_sql_clause_component_f1),
    5: ("Latency & Efficiency Analysis", plot_05_latency_efficiency_analysis),
    6: ("Latency Component Breakdown", plot_06_latency_component_breakdown),
    7: ("Error Taxonomy Distribution", plot_07_error_taxonomy_analysis),
    8: ("Query Structural Complexity", plot_08_query_structural_complexity),
    9: ("Executive Summary Dashboard", plot_09_comprehensive_evaluation_dashboard),
    10: ("EX with Wilson 95% CI", plot_10_ex_confidence_intervals),
    11: ("EX Heatmap Mode x Difficulty", plot_11_heatmap_mode_difficulty),
    12: ("Component F1 Radar", plot_12_radar_component_f1),
    13: ("Paired Effects (McNemar)", plot_13_paired_effects),
    14: ("Outcome Patterns (UpSet-style)", plot_14_outcome_patterns),
    15: ("SPLADE Retrieval Analysis", plot_15_splade_retrieval_analysis),
    16: ("Query Decomposition Analysis", plot_16_query_decomposition_analysis),
    17: ("Primary Error Composition", plot_17_primary_error_composition),
    18: ("Latency ECDF", plot_18_latency_ecdf),
    19: ("Complexity Degradation", plot_19_complexity_degradation),
    20: ("Delta EX vs Baseline", plot_20_delta_vs_baseline),
    21: ("Hard Case Profile", plot_21_hard_case_profile),
    22: ("SQL Error Distribution Heatmap", plot_22_error_distribution_heatmap),
    23: ("EX by Difficulty (Line + Markers)", plot_23_ex_difficulty_line_markers),
    24: ("Clause F1 Dot Plot", plot_24_clause_f1_dot_plot),
    25: ("Executability by Difficulty", plot_25_executability_by_difficulty),
    26: ("EX and Executability by Difficulty (2-Panel)", plot_26_ex_and_executability_by_difficulty),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Skrip Visualisasi Data Evaluasi Text-to-SQL untuk Jurnal Q1 / Tesis."
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="",
        help="Path ke direktori hasil evaluasi (default: auto-detect 'results' atau 'results p')"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="figures",
        help="Direktori penyimpanan grafik (default: 'figures' di dalam folder evaluasi)"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolusi raster PNG (default: 300)"
    )
    parser.add_argument(
        "--format",
        choices=["png", "pdf", "both"],
        default="both",
        help="Format output file (default: 'both' menghasilkan PNG dan PDF)"
    )
    parser.add_argument(
        "--charts",
        nargs="+",
        type=int,
        default=list(ALL_PLOTS.keys()),
        help="Nomor grafik yang ingin dibuat (default: semua 1-21)"
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    eval_dir = script_dir.parent if script_dir.name in ("script", "scripts") else script_dir
    base_results = Path(args.results_dir) if args.results_dir else eval_dir
    if not base_results.is_absolute():
        base_results = eval_dir / base_results

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = eval_dir / out_dir

    print("=" * 72)
    print("  GENERATOR GRAFIK EVALUASI TEXT-TO-SQL (Q1 PUBLICATION READY)")
    print("=" * 72)
    print(f"Direktori Evaluasi : {eval_dir}")
    print(f"Format Output       : {args.format.upper()} (DPI: {args.dpi})")
    print(f"Folder Output       : {out_dir}")
    print("-" * 72)

    loader = EvaluationDataLoader(base_results)
    print(f"Direktori Data      : {loader.results_dir}")
    print(f"Summary JSON        : {'[OK]' if loader.summary_json else '[MISSING]'}")
    print(f"Summary CSV         : {'[OK]' if loader.summary_df is not None else '[MISSING]'}")
    print(f"Detail CSV          : {'[OK]' if loader.detail_df is not None else '[MISSING]'}")
    print(f"Error Taxonomy      : {'[OK]' if loader.error_counts else '[MISSING]'}")
    print("-" * 72)

    generated_count = 0
    total_files = []

    for num in args.charts:
        if num not in ALL_PLOTS:
            print(f"  [WARN] Nomor grafik {num} tidak dikenal (pilih 1-{len(ALL_PLOTS)}).")
            continue
        name, func = ALL_PLOTS[num]
        print(f"  [{num}/{len(ALL_PLOTS)}] Membuat: {name} ...", end=" ", flush=True)
        try:
            saved = func(loader, out_dir, dpi=args.dpi, fmt=args.format)
            if saved:
                file_names = ", ".join(f.name for f in saved)
                print(f"[SELESAI] -> {file_names}")
                total_files.extend(saved)
                generated_count += 1
            else:
                print("[LEWATI / DATA KURANG]")
        except Exception as e:
            print(f"[GAGAL]: {e}")
            import traceback
            traceback.print_exc()

    print("=" * 72)
    print(f"SUKSES! Berhasil membuat {generated_count} jenis grafik ({len(total_files)} file).")
    print(f"Semua grafik tersimpan di: {out_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()
