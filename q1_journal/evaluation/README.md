# Panduan Struktur Folder Evaluasi (`q1_journal/evaluation`)

Folder ini disusun agar setiap data, tabel, laporan analisis, maupun grafik publikasi dapat langsung ditemukan berdasarkan kebutuhan.

---

## Peta Cepat Kebutuhan Data → File

| Kebutuhan Data / Naskah | Buka File Ini |
| :--- | :--- |
| **Tabel 2** (EX, EM, Micro F1, Validitas per mode & tingkat kesulitan) | `results/01_summary/summary_all_modes.csv` (Excel) atau `summary_all_modes.json` |
| **Tabel 3** (Keberhasilan parsing plan QD & EX per status parsing) | `results/03_stage_splade_qd/stage_analysis_report.txt` |
| **Tabel 4** (Column/Table recall SPLADE, full hit, kolom terlewat) | `results/03_stage_splade_qd/stage_analysis_report.txt` & `stage_analysis_per_query.csv` |
| **Tabel 5** (Uji McNemar berpasangan & distribusi latensi) | `results/01_summary/statistical_mcnemar_latency.txt` |
| **Laporan gabungan lengkap semua mode** (Section 1–15) | `results/01_summary/report_all_modes.txt` |
| **Data mentah per soal** (400 baris = 4 mode × 100 soal, semua metrik) | `results/02_detail_per_query/detail_all_modes.csv` |
| **Taksonomi kesalahan & perbandingan berpasangan** (sumber Gambar 6) | `results/04_error_analysis/error_taxonomy_report.txt` & `error_per_failed_query.csv` |
| **Inspeksi mendalam per soal** (Gold, Pred, Komponen, **SPLADE**, **QD**) | `results/04_error_analysis/deep_error_analysis_all.txt` |
| **Data khusus 1 konfigurasi saja** (`baseline`, `only_splade`, `only_qd`, `qd_splade`) | `results/05_by_mode/<nama_mode>/` |
| **Gambar 3, 4, 5, 6 siap pasang ke naskah Word** | `figures/paper/` (PNG) & `figures/paper/pdf/` (PDF vektor) |
| **Seluruh 26 grafik tambahan/eksplorasi** | `figures/supplementary/png/` & `figures/supplementary/pdf/` |

---

## Struktur Direktori

```text
evaluation/
├── README.md                                        # Panduan cepat ini
├── run_all_evaluation.py                            # Master runner seluruh pipeline evaluasi
│
├── scripts/                                         # Skrip evaluasi (berurutan 01-05)
│   ├── 01_evaluate_all_modes.py                     # Evaluasi utama EX, EM, F1, validitas, McNemar, deep error
│   ├── 02_stage_analysis_qd_splade.py               # Analisis per-tahap SPLADE retrieval & QD parsing
│   ├── 03_merge_all_modes_report.py                 # Gabungkan laporan lengkap all-modes (Section 1-15)
│   ├── 04_error_analysis.py                         # Analisis taksonomi error & efek berpasangan
│   └── 05_generate_charts.py                        # Generator grafik publikasi (otomatis mengisi figures/paper/)
│
├── results/
│   ├── 01_summary/                                  # Ringkasan utama & uji statistik
│   │   ├── summary_all_modes.csv
│   │   ├── summary_all_modes.json
│   │   ├── report_all_modes.txt
│   │   ├── ablation_comparison.txt
│   │   └── statistical_mcnemar_latency.txt
│   │
│   ├── 02_detail_per_query/                         # Data detail 400 baris (4 mode x 100 soal)
│   │   └── detail_all_modes.csv
│   │
│   ├── 03_stage_splade_qd/                          # Hasil evaluasi tahap SPLADE & QD
│   │   ├── stage_analysis_report.txt
│   │   ├── stage_analysis_summary.json
│   │   └── stage_analysis_per_query.csv
│   │
│   ├── 04_error_analysis/                           # Taksonomi error & deep error per soal
│   │   ├── error_taxonomy_report.txt
│   │   ├── error_taxonomy_summary.json
│   │   ├── error_per_failed_query.csv
│   │   ├── error_paired_comparison.csv
│   │   └── deep_error_analysis_all.txt
│   │
│   └── 05_by_mode/                                  # Arsip terpisah per konfigurasi
│       ├── baseline/      (summary.csv/json, detail.csv, report.txt, per_test.txt, deep_error_analysis.txt)
│       ├── only_splade/
│       ├── only_qd/
│       └── qd_splade/
│
└── figures/
    ├── paper/                                       # 4 gambar utama naskah publikasi (PNG 300 DPI)
    │   ├── Gambar_3_em_by_difficulty.png
    │   ├── Gambar_4_ex_and_executability_by_difficulty.png
    │   ├── Gambar_5_clause_component_f1.png
    │   ├── Gambar_6_error_distribution_heatmap.png
    │   └── pdf/                                     # Versi PDF vektor keempat gambar naskah
    └── supplementary/                               # Semua 26 grafik (01-26)
        ├── png/
        └── pdf/
```

---

## Cara Menjalankan Ulang

- **Jalankan seluruh pipeline evaluasi:**
  ```powershell
  python q1_journal/evaluation/run_all_evaluation.py
  ```
- **Perbarui grafik utama naskah saja (Gambar 3, 4, 5, 6):**
  ```powershell
  python q1_journal/evaluation/scripts/05_generate_charts.py --charts 3 4 22 26
  ```
