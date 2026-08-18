# Tutorial Evaluasi Jurnal Q1 (Text2SQL)

Direktori `q1_journal` berisi dua script utama yang terhubung untuk menghasilkan data metrik evaluasi yang komprehensif, siap pakai untuk lampiran Jurnal Publikasi Q1 dan Buku Tugas Akhir (Skripsi).

**Alur Kerja Utama:**
1. `q1_evaluator.py` : Melakukan proses *inference* (menjalankan model LLM) dan menghasilkan log *raw* per-query (`.jsonl`).
2. `evaluasi_q1.py`  : Menganalisis log `.jsonl` tersebut dan mencetak laporan naratif, tabel metrik agregat, dan *deep error analysis*.

---

## Prasyarat
Sebelum menjalankan evaluasi, pastikan:
1. Virtual environment Python Anda sudah aktif.
2. Service LLM/vLLM (jika menggunakan API lokal) sudah berjalan.
3. **PostgreSQL** sudah menyala (kredensial default: `localhost:5432`, user `postgres`, password `4umarbinabdulaziz`, database `llm_text_to_sql`). Database ini dibutuhkan untuk menghitung metrik **EX (Execution Accuracy)**.

---

## Langkah 1: Menjalankan Inference (`q1_evaluator.py`)

Script ini akan menjalankan 60 soal *Ground Truth* terhadap model LLM Anda, mengatur Ablation Study (4 mode), dan merekam setiap *latency*, *retrieval recall*, dan status SQL.

**Perintah Default (Sangat Direkomendasikan):**
```powershell
python q1_journal/inference/q1_evaluator.py
```
*(Perintah ini akan menjalankan seluruh 60 soal pada ke-4 mode ablation secara berurutan dan menyimpan hasilnya di folder `results/`.)*

### Flag Berguna (Opsional)
- `--fresh` : Menghapus riwayat output evaluasi sebelumnya sebelum memulai yang baru.
- `--resume` : Jika sebelumnya proses terhenti (misal mati lampu atau `Ctrl+C`), gunakan flag ini agar script melanjutkan evaluasi dari test yang belum dikerjakan.
- `--mode <nama_mode>` : Menjalankan satu mode spesifik saja (Pilihan: `cot_splade`, `only_cot`, `only_splade`, `baseline`).
- `--test <id_soal>` : Menjalankan evaluasi khusus untuk satu soal saja (misal: `--test 56`).
- `--no-exec` : Mengabaikan uji PostgreSQL. Gunakan ini jika database sedang offline (nilai EX akan menjadi `N/A`).
- `--easy`, `--medium`, `--hard`, `--extra` : Menjalankan evaluasi spesifik untuk tingkat kesulitan tertentu.

**Contoh Penggunaan:**
```powershell
# Melanjutkan evaluasi yang terputus khusus untuk mode baseline
python q1_journal/inference/q1_evaluator.py --resume --mode baseline
```

---

## Langkah 2: Generate Laporan Q1 (`evaluasi_q1.py`)

Setelah `q1_evaluator.py` selesai 100%, Anda perlu memproses log tersebut menjadi bentuk yang cantik dan bisa di-_copy-paste_ ke Microsoft Word / Excel.

**Perintah Default (Sangat Direkomendasikan):**
```powershell
python q1_journal/evaluation/evaluasi_q1.py --all-modes --use-default-pg --deep-errors
```

### Flag Penjelasan:
- `--all-modes` : Secara otomatis mencari dan membandingkan ke-4 mode di dalam folder `results/`.
- `--use-default-pg` : Mengaktifkan kembali perhitungan *Execution Accuracy (EX)* menggunakan koneksi default ke PostgreSQL.
- `--deep-errors` : Membuat file *Deep Error Analysis* (Analisis mendalam mengapa sebuah query gagal: misalnya kolom tidak ditemukan, salah table, halusinasi CoT).

### Flag Berguna Lainnya:
- `--failures-only` : (Digunakan bersama `--deep-errors`). Hanya menganalisis dan mencetak test yang benar-benar **gagal** saja (EX salah atau F1 < 1.0). Ini akan membuat file log error jauh lebih ringkas.

---

## Struktur Output Akhir

Semua output akan tersusun sangat rapi di dalam folder `BE-text2sql/q1_journal/results/` dengan struktur berikut:

```text
results/
├── ablation_comparison.txt          <-- Tabel Perbandingan Utama (Taruh di Bab Hasil Evaluasi Skripsi/Jurnal)
├── deep_error_analysis_all.txt      <-- Gabungan seluruh error analisis
│
├── cot_splade/                      <-- (Folder per-mode eksperimen)
│   ├── deep_error_analysis_cot_splade.txt   <-- Analisis kesalahan khusus mode ini
│   ├── evaluasi_q1_cot_splade.txt           <-- Laporan naratif lengkap (F1 per clause, EX, dll)
│   ├── evaluasi_q1_detail_cot_splade.csv    <-- Buka di Excel! Raw data untuk 60 baris test
│   ├── evaluasi_q1_summary_cot_splade.csv   <-- Rekap pivot table (Micro F1, Schema rate, Latency)
│   └── test_growntruth_type_cot_splade.jsonl<-- File raw sumber (di-generate oleh q1_evaluator)
│
├── baseline/
│   ├── ...
├── only_cot/
│   ├── ...
└── only_splade/
    ├── ...
```

### Cara Memanfaatkan Data:
1. **Untuk Jurnal Q1 (Tabel Utama):** Buka file `ablation_comparison.txt`. Anda akan melihat metrik EX dan F1 dijajarkan rapi antar 4 mode.
2. **Untuk Analisis Kuantitatif Detail:** Buka `evaluasi_q1_summary_<mode>.csv` di Microsoft Excel.
3. **Untuk Bab Diskusi / Kualitatif:** Buka `deep_error_analysis_<mode>.txt`. Laporan ini berisi *Root Cause Analysis* dan *Component Mismatch* secara mendalam untuk menjelaskan kepada *Reviewer Jurnal* mengapa model gagal di pertanyaan *Hard*.
