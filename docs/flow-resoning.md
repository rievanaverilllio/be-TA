# Dokumentasi Alur Runtime Pipeline Text-to-SQL (SPLADE + Query Decomposition + Llama-3)

Dokumen ini menjelaskan alur kerja (*runtime pipeline*) sistem Text-to-SQL pada repositori skripsi ini. Sistem memanfaatkan kombinasi **Pencarian Skema SPLADE (Schema Retrieval)**, **Penalaran Pemecahan Kueri CoT (Query Decomposition)**, dan **Model Bahasa Llama-3 Hasil Fine-Tuning** untuk menerjemahkan pertanyaan pengguna dalam bahasa alami menjadi kueri SQL yang valid dan akurat (berdasarkan implementasi pada berkas [`resoning_and_inference/01-query_under_standing - query decomp.py`](file:///d:/Vann/TA%20(SKRIPSI)/Project/text2sql-runtime/BE-text2sql/resoning_and_inference/01-query_under_standing%20-%20query%20decomp.py) dan [`pre-processing-model/04-text_indexing.py`](file:///d:/Vann/TA%20(SKRIPSI)/Project/text2sql-runtime/BE-text2sql/pre-processing-model/04-text_indexing.py)).

---

## 1. Diagram Alur Pipeline (Flowchart)

```mermaid
flowchart TB

    %% Definisi Style
    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef decisionClass fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef bypassClass fill:#f5f5f5,stroke:#9e9e9e,stroke-width:1.5px,stroke-dasharray: 4 4;

    %% Data Input Awal
    USER_QUERY[/"Pertanyaan Pengguna\n(Bahasa Alami)"/]:::dataClass
    DB_DDL[("Skema Database Relasional\n(db.sql)")]:::dataClass

    %% Subgraph 1: Pra-Pemrosesan & Pengindeksan (Offline)
    subgraph PreProcessing ["1. Pra-Pemrosesan & Pengindeksan Skema (Proses Awal / Offline)"]
        direction TB
        DESC_JSON["Deskripsi Metadata Skema\n(Folder 03-schema-description)"]:::dataClass --> LOAD_SCHEMA("Muat Metadata Tabel & Kolom"):::processClass
        LOAD_SCHEMA --> SPLADE_MODEL("Ekstraksi Vektor SPLADE\n(naver/splade-cocondenser-ensembledistil)"):::processClass
        SPLADE_MODEL --> VEC_STORE[("Penyimpanan Vektor (Vector Store)\ntables.npz & columns.npz")]:::dataClass
    end

    %% Subgraph 2: Pencarian Skema (Step 1)
    subgraph RetrievalPhase ["2. Tahap Pencarian & Pemilihan Skema (Schema Retrieval)"]
        direction TB
        CFG_RETRIEVAL{"Gunakan Pencarian SPLADE?\n(disable_splade)"}:::decisionClass

        %% Jalur SPLADE
        CFG_RETRIEVAL -- "Ya\n(disable_splade=False)" --> SPLADE_SEARCH("Cari Kolom & Tabel Relevan via SPLADE\n(Batch Cosine Similarity NumPy)"):::processClass
        SPLADE_SEARCH --> TOP_K["Kandidat Kolom & Tabel Teratas\n(Top-10 Kolom, Top-5 Tabel)"]:::dataClass

        %% Jalur Full Schema
        CFG_RETRIEVAL -- "Tidak\n(disable_splade=True)" --> LOAD_FULL("Muat Seluruh Skema dari db.sql\n(_load_db_schema_from_db_sql)"):::bypassClass
        LOAD_FULL --> ALL_COLS["Seluruh Kolom Skema\n(semua tabel.kolom)"]:::dataClass

        TOP_K --> CANDIDATES_RAW["candidates_raw\n(Kumpulan Kolom & Tabel Terpilih)"]:::dataClass
        ALL_COLS --> CANDIDATES_RAW
    end

    %% Subgraph 3: Pemecahan Kueri / CoT (Step 2)
    subgraph DecompPhase ["3. Tahap Pemecahan Masalah Logika (CoT Query Decomposition)"]
        direction TB
        CFG_DECOMP{"Pilihan Mode Penalaran?\n(decomp_mode)"}:::decisionClass

        %% Mode LLM
        CFG_DECOMP -- "Mode 'llm'" --> CHECK_CACHE{"Ada di\n_decomp_cache?"}:::decisionClass
        CHECK_CACHE -- "Ya (Cache Hit)" --> CACHED_STEPS["Kembalikan Hasil Tersimpan"]:::dataClass
        CHECK_CACHE -- "Tidak (Cache Miss)" --> FEW_SHOT_PROMPT("Susun Few-Shot Prompt Dekomposisi\n(FEW_SHOT_DECOMP + pertanyaan)"):::processClass
        FEW_SHOT_PROMPT --> LLM_DECOMP("LLM Menghasilkan Rencana Langkah\n(Model Llama-3 Fine-Tuned)"):::processClass
        LLM_DECOMP --> RAW_STEPS[/"Teks Hasil: '1. ...'"/]:::dataClass
        RAW_STEPS --> PARSE_STEPS("Ekstrak & Validasi Langkah Bernomor\n(STEP_RE, maks. 4 langkah)\nPastikan Bukan Perintah SQL"):::processClass
        PARSE_STEPS --> VALIDATE_STEPS{"Format Langkah Valid?\n(decomp_parse_ok)"}:::decisionClass
        VALIDATE_STEPS -- "Ya (Berhasil)" --> STEPS_OK["steps = [Langkah 1, Langkah 2, ...]"]:::dataClass
        VALIDATE_STEPS -- "Tidak (Gagal)" --> FALLBACK_DECOMP("Fallback:\nsteps = [], decomp_parse_ok = False"):::processClass

        %% Mode Oracle
        CFG_DECOMP -- "Mode 'oracle'" --> STEPS_ORACLE["steps = oracle_steps\n(Langkah Kunci Jawaban Ideal)"]:::dataClass

        %% Mode None
        CFG_DECOMP -- "Mode 'none'" --> BYPASS_DECOMP("reasoning_trace = None\n(Lewati Tahap Penalaran)"):::bypassClass

        %% Unifikasi Output CoT
        CACHED_STEPS --> REASONING_TRACE["reasoning_trace\n{'steps':..., 'decomp_parse_ok':..., 'mode':...}"]:::dataClass
        STEPS_OK --> REASONING_TRACE
        FALLBACK_DECOMP --> REASONING_TRACE
        STEPS_ORACLE --> REASONING_TRACE
        BYPASS_DECOMP --> REASONING_TRACE
    end

    %% Subgraph 4: Penyusunan Prompt SQL (Step 3)
    subgraph PromptBuilderPhase ["4. Tahap Penyusunan Prompt SQL"]
        direction TB
        FILTER_COLS("Validasi Kolom dengan db.sql\n(_filter_allowed_columns_by_db_sql_schema)\nBuang Kolom Fiktif / Halusinasi"):::processClass
        FILTER_COLS --> VALID_COLS["columns_for_sql\n(Kolom Tervalidasi)"]:::dataClass

        COMPACT_SCHEMA("Format Ringkas Skema:\nnama_tabel: kolom_1, kolom_2, ...\n(_compact_schema)"):::processClass
        VALID_COLS --> COMPACT_SCHEMA

        EXTRACT_FK("Ekstrak Relasi Foreign Key\nAntar-Tabel dari db.sql\n(_join_pairs_for_tables)"):::processClass
        EXTRACT_FK -->|"Tambahkan baris: -- FK: tabel_a.id = tabel_b.id"| COMPACT_SCHEMA

        ASSEMBLE_PROMPT("Gabungkan ke Prompt Lengkap (_build_sql_prompt):\n1. Skema Kolom & Relasi FK\n2. ### Question: [query]\n3. ### Steps: [langkah] (jika ada)\n4. ### SQL:"):::processClass
        COMPACT_SCHEMA --> ASSEMBLE_PROMPT

        ASSEMBLE_PROMPT --> SQL_PROMPT["Teks Prompt SQL Siap Kirim"]:::dataClass
    end

    %% Subgraph 5: Pembuatan & Pembersihan SQL (Step 4)
    subgraph SQLGenPhase ["5. Tahap Pembuatan & Pembersihan Kueri SQL"]
        direction TB
        LLM_SQL("LLM Menghasilkan Kueri SQL\n(Single-Pass, temperature=0.0, stop=[';'])"):::processClass
        LLM_SQL --> RAW_SQL[/"Kueri SQL Mentah (raw_sql)"/]:::dataClass

        CLEAN_SQL("_clean_sql():\nEkstrak mulai kata kunci SELECT\nBuang tanda kutip Markdown\nPastikan diakhiri titik koma"):::processClass
        RAW_SQL --> CLEAN_SQL

        DEDUP_COND("_dedup_boolean_conditions():\nHapus Kondisi WHERE Duplikat\nsecara Depth-Aware (cegah kerusakan subquery)"):::processClass
        CLEAN_SQL --> DEDUP_COND

        DEDUP_COND --> FINAL_SQL(["sql_final\n(Kueri SQL Akhir Siap Pakai)"]):::dataClass
    end

    %% Alur Antar-Tahap (Alur Data & Eksekusi Terpadu)
    DB_DDL -.-> |Parsing CREATE TABLE| LOAD_FULL
    DB_DDL -.-> |Cek Keberadaan Kolom di Database| FILTER_COLS
    DB_DDL -.-> |Ambil Definisi FOREIGN KEY| EXTRACT_FK
    VEC_STORE -.-> |Vektor Indeks Skema| SPLADE_SEARCH

    USER_QUERY --> CFG_RETRIEVAL
    USER_QUERY --> CFG_DECOMP
    USER_QUERY -.-> |Suntikkan Teks Pertanyaan| ASSEMBLE_PROMPT

    CANDIDATES_RAW --> FILTER_COLS
    REASONING_TRACE --> ASSEMBLE_PROMPT
    SQL_PROMPT --> LLM_SQL
```

---

## 2. Penjelasan Detail Tiap Tahapan Pipeline

### Tahap 1: Pra-Pemrosesan & Pengindeksan Skema (`04-text_indexing.py`)
- **Tujuan**: Menyiapkan kamus representasi vektor dari skema database agar sistem dapat mencari tabel dan kolom yang cocok secara otomatis berdasarkan makna pertanyaan pengguna.
- **Masukan Data**:
  1. `03-schema-description/*.json`: Berkas berisi deskripsi kontekstual untuk setiap tabel dan kolom.
- **Model Enkoder**: Menggunakan model sparse encoder `naver/splade-cocondenser-ensembledistil`.
- **Hasil**: Berkas indeks vektor di dalam folder `.vector_store/` (`tables.npz`, `columns.npz`, dan `meta.json`). Tahap ini dijalankan sekali (*offline*) sebelum aplikasi inferensi digunakan.

---

### Tahap 2: Pencarian & Pemilihan Skema (`ask()` — Step Retrieval)
Menentukan tabel dan kolom mana yang relevan dengan pertanyaan pengguna untuk mendukung perbandingan eksperimen (uji ablasi). Dikendalikan oleh parameter `disable_splade`:

- **Jalur SPLADE Aktif (`disable_splade=False`)**:
  - Memanggil fungsi `get_splade_candidates()`.
  - Pertanyaan pengguna diubah menjadi vektor SPLADE menggunakan `embed_text()`.
  - Sistem menghitung tingkat kemiripan makna (*batch cosine similarity*) terhadap seluruh tabel dan kolom menggunakan operasi matriks NumPy — menggantikan loop `O(n)` lama demi efisiensi komputasi.
  - Memilih kandidat kolom teratas (*Top-K*, bawaan: 10 kolom dari Top-5 tabel) untuk memperkecil ruang pencarian model.
  - Jika `vector_store` tersedia (`.vector_store/`), digunakan metode `_score_tables_with_vector_store()`; jika tidak, fallback ke `mod.search_schema()`.
- **Jalur Seluruh Skema / Bypass SPLADE (`disable_splade=True`)**:
  - Melewati pencarian SPLADE dan langsung memanggil `_load_db_schema_from_db_sql()`.
  - Menghasilkan seluruh kolom dari semua tabel dalam `db.sql` (di-*sort* per tabel dan kolom) sebagai `candidates_raw`.
  - Digunakan untuk konfigurasi `A_base` (baseline) dan `C_decomp` (only_qd).

---

### Tahap 3: Pemecahan Masalah Logika / CoT (`ask()` — Step Decomposition)
- **Tujuan**: Memecah pertanyaan kompleks menjadi langkah-langkah logika sederhana tanpa menyebutkan nama tabel/kolom secara langsung, sehingga model dapat memahami alur berpikir (*Chain-of-Thought*) sebelum membuat SQL.
- **Cache Dekomposisi**: Sebelum memanggil LLM, sistem memeriksa `_decomp_cache`. Jika kueri yang sama sudah pernah didekomposisi, hasilnya langsung dikembalikan tanpa memanggil LLM kembali — menghemat waktu komputasi.
- **Pilihan Mode (`decomp_mode`)**:
  - `"llm"` (pada konfigurasi `C_decomp` dan `E_both`):
    - Memberikan beberapa contoh (*few-shot prompt*, `FEW_SHOT_DECOMP`) kepada LLM untuk memecah pertanyaan menjadi maksimal 4 langkah bernomor.
    - Sistem mengekstrak langkah menggunakan ekspresi reguler `STEP_RE`. Jika format valid dan bukan berupa perintah SQL mentah (dicek dengan `SQL_START_RE`), langkah ini digunakan sebagai panduan berpikir.
    - Jika format gagal dipahami (`decomp_parse_ok=False`), sistem otomatis melakukan **cadangan aman (fallback)**: `steps = []` — mengosongkan langkah agar tidak merusak kualitas prompt SQL.
    - Hasil dekomposisi yang berhasil disimpan ke `_decomp_cache` untuk efisiensi.
  - `"none"` (pada konfigurasi `A_base` dan `B_splade`):
    - Melewati tahap pemecahan masalah; `reasoning_trace = None`.
    - LLM untuk dekomposisi **tidak dipanggil** sama sekali.
  - `"oracle"`:
    - Menggunakan langkah ideal buatan manusia yang diberikan melalui parameter `oracle_steps` untuk mengukur batas performa tertinggi (*upper bound*).

---

### Tahap 4: Penyusunan Prompt SQL (`ask()` — Step Prompt Building)
- **Pencegahan Kolom Fiktif**: Seluruh kolom kandidat (`candidates_raw`) pertama disalin ke `columns_for_sql`, kemudian disaring terhadap skema asli `db.sql` melalui `_filter_allowed_columns_by_db_sql_schema()`. Kolom `table.column` yang tidak terdaftar di database akan dibuang agar model tidak berhalusinasi.
- **Format Skema Ringkas** (`_compact_schema()`): Mengelompokkan kolom berdasarkan tabelnya dengan format `nama_tabel: kolom_1, kolom_2, ...` dan menambahkan relasi kunci (*Foreign Key*, contoh: `-- FK: tabel_a.id = tabel_b.id`) dari `_join_pairs_for_tables()` agar model memahami cara menggabungkan tabel (*JOIN*).
- **Penggabungan Prompt Seragam** (`_build_sql_prompt()`): Seluruh konteks digabungkan ke dalam satu template yang rapi dan seragam:
  ```text
  [Skema Kolom Ringkas & Relasi Foreign Key]

  ### Question:
  [Pertanyaan Pengguna]

  ### Steps:
  1. [Langkah Logika 1]
  2. [Langkah Logika 2]

  ### SQL:
  ```
  > Blok `### Steps:` **hanya ditambahkan** jika `reasoning_trace` tidak `None` dan memiliki `steps` yang tidak kosong.

---

### Tahap 5: Pembuatan & Pembersihan Kueri SQL (`ask()` — Step SQL Generation)
- **Pembuatan SQL oleh Model** (`_generate_sql()`):
  - Model inferensi: Llama-3 Instruct GGUF hasil fine-tuning (`merged-llama3-instruct-sql.Q8_0.gguf`).
  - Dijalankan secara deterministik (*single-pass*, tanpa loop perbaikan berulang) dengan parameter: `temperature=0.0`, `repeat_penalty=1.0`, `stop=[";"]`.
- **Pembersihan Otomatis**:
  1. `_clean_sql()`: Mengambil kueri mulai dari kata kunci `SELECT`, membuang tanda kutip Markdown, dan memastikan diakhiri titik koma (`;`).
  2. `_dedup_boolean_conditions()`: Menghapus syarat filter `WHERE` yang ganda/berulang secara aman menggunakan parser *depth-aware* (melacak kedalaman tanda kurung & tanda kutip) tanpa mengganggu struktur subquery bersarang.
- **Hasil Akhir** (`sql_final`): Menghasilkan perintah SQL yang bersih, siap dieksekusi, dan bebas kesalahan format.

---

## 3. Matriks Konfigurasi Pengujian (Uji Ablasi)

Pipeline ini mendukung 4 konfigurasi eksperimen utama yang didefinisikan dalam `CONFIGS` (list objek `AblationConfig`), serta mode oracle yang dapat ditambahkan secara dinamis:

| Kode Konfigurasi | `use_splade` | `decomp_mode` | Penjelasan Perlakuan |
| :--- | :---: | :---: | :--- |
| **`A_base`** | `False` | `"none"` | **Baseline**: Seluruh Skema, tanpa CoT |
| **`B_splade`** | `True` | `"none"` | **SPLADE Only**: Pencarian SPLADE, tanpa CoT |
| **`C_decomp`** | `False` | `"llm"` | **CoT Only**: Seluruh Skema + Pemecahan Kueri CoT |
| **`E_both`** | `True` | `"llm"` | **Pipeline Penuh**: SPLADE + Pemecahan Kueri CoT |
| *(Oracle)* | *Fleksibel* | `"oracle"` | **Batas Atas**: Langkah Penalaran Ground Truth (Buatan Manusia) |

> **Catatan**: Konfigurasi oracle tidak terdaftar dalam `CONFIGS` dan dipanggil secara manual dengan menyediakan parameter `oracle_steps` saat memanggil fungsi `ask()`. Variasi kontrol prompt (`D_control` dan `F_control_splade`) telah dihapus dari `CONFIGS` dan pipeline runtime (`decomp_mode` kini hanya mendukung `"none"`, `"llm"`, dan `"oracle"`), sehingga pengujian berfokus murni pada 4 konfigurasi ortogonal inti.

---

## 4. Perubahan Utama dari Desain Lama ke Desain Sekarang

1. **Pemisahan Peran yang Jelas**:
   - *Desain Lama*: Pemecahan masalah meminta model memilih kolom dan tabel dalam bentuk JSON rumit, sehingga peran SPLADE dan CoT bercampur.
   - *Desain Sekarang*: Pemecahan masalah murni menghasilkan langkah logika berbahasa Inggris tanpa nama tabel/kolom, sehingga kontribusi pencarian SPLADE dan penalaran CoT dapat diuji secara terpisah dan adil.
2. **Penghapusan Loop Perbaikan Berulang (Self-Correction Loop)**:
   - *Desain Lama*: Model mencoba memperbaiki SQL hingga 3 kali saat terjadi galat, yang memakan waktu lama dan sering tidak efektif.
   - *Desain Sekarang*: Menggunakan pembuatan SQL langsung (*single-pass*) yang diperkuat dengan pembersihan aturan deterministik (`_clean_sql` dan deduplikasi kondisi `WHERE`).
3. **Format Prompt Standar & Ringkas**:
   - Format prompt disamakan untuk seluruh variasi pengujian agar hasil evaluasi murni mencerminkan pengaruh modul yang diuji, bukan karena perbedaan instruksi prompt.
4. **Kecepatan Komputasi Lebih Optimal**:
   - Perhitungan kemiripan vektor SPLADE diubah menggunakan operasi matriks NumPy (*batch cosine similarity*), mempercepat waktu pencarian skema secara signifikan dibandingkan loop `O(n)` sebelumnya.
5. **Cache Dekomposisi**:
   - Ditambahkan `_decomp_cache` (dictionary global) untuk menyimpan hasil dekomposisi per kueri. Kueri yang sama tidak akan memanggil LLM dekomposisi dua kali, menghemat latensi pada skenario evaluasi berulang.
6. **Penghapusan Variasi Uji Ablasi Kontrol**:
   - Konfigurasi kontrol prompt (`D_control` dan `F_control_splade`) yang menyuntikkan query asli sebagai langkah penalaran telah dieliminasi dari pipeline utama. Matriks eksperimen kini berfokus murni pada 4 konfigurasi ortogonal (`A_base`, `B_splade`, `C_decomp`, dan `E_both`) untuk mengukur kontribusi SPLADE dan CoT secara adil dan terisolasi.
