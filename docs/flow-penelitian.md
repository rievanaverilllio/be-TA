# Alur Penelitian Skripsi — Bab 3
# Sistem Text-to-SQL Berbasis Chain-of-Thought dan SPLADE untuk Domain HR Database

---

## 1. Gambaran Umum Alur Penelitian (Overview)

Diagram berikut menunjukkan seluruh tahapan penelitian secara ringkas. Setiap blok merepresentasikan satu fase utama yang kemudian dirinci lebih lanjut pada **Bagian 2** melalui subgraph terpisah.

```mermaid
flowchart LR
    classDef blockClass fill:#1e3a5f,stroke:#4fc3f7,stroke-width:2.5px,color:#fff,font-weight:bold;
    classDef arrowLabel font-size:11px;

    START(["🔬 Mulai"]):::blockClass

    subgraph BLK1 ["📦 Blok 1\nPersiapan Data & Skema"]
        direction TB
        b1a["Pengumpulan\nDataset HR"]
        b1b["Pembuatan Deskripsi\nMetadata Skema"]
        b1c["Dataset Pertanyaan\n& Ground Truth SQL"]
        b1d["Klasifikasi Kesulitan\n(Easy/Medium/Hard/Extra)"]
        b1a --> b1b --> b1c --> b1d
    end

    subgraph BLK2 ["🔍 Blok 2\nPengindeksan SPLADE"]
        direction TB
        b2a["Muat Metadata\nSkema JSON"]
        b2b["Komputasi\nSparse Embedding"]
        b2c[("Vector Store\n.vector_store/")]
        b2a --> b2b --> b2c
    end

    subgraph BLK3 ["🤖 Blok 3\nFine-Tuning Model"]
        direction TB
        b3a["Dataset Training\nText-to-SQL"]
        b3b["Fine-Tuning\nLoRA + SFT"]
        b3c[("Model Fine-Tuned\nLlama-3 GGUF")]
        b3a --> b3b --> b3c
    end

    subgraph BLK4 ["⚙️ Blok 4\nRuntime Inference"]
        direction TB
        b4a["Schema\nRetrieval"]
        b4b["CoT Query\nDecomposition"]
        b4c["SQL Prompt\nBuilding"]
        b4d["SQL Generation\n& Cleaning"]
        b4a --> b4b --> b4c --> b4d
    end

    subgraph BLK5 ["📊 Blok 5\nEvaluasi & Analisis"]
        direction TB
        b5a["Jalankan 4\nKonfigurasi Ablasi"]
        b5b["Eksekusi SQL\ndi Database HR"]
        b5c["Hitung EA &\nComponent F1"]
        b5d["Analisis &\nKesimpulan"]
        b5a --> b5b --> b5c --> b5d
    end

    END(["✅ Selesai"]):::blockClass

    START --> BLK1
    BLK1 -->|"Metadata Skema\n(JSON)"| BLK2
    BLK1 -->|"Dataset Training"| BLK3
    BLK2 -->|"Vector Store"| BLK4
    BLK3 -->|"Model GGUF"| BLK4
    BLK4 -->|"SQL Prediksi"| BLK5
    BLK5 --> END
```

---

## 2. Diagram Alur Detail Per Blok Penelitian

```mermaid
flowchart TD
    classDef phaseClass fill:#1e3a5f,stroke:#4fc3f7,stroke-width:2px,color:#fff;
    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef decisionClass fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef evalClass fill:#fce4ec,stroke:#c62828,stroke-width:2px;
    classDef outputClass fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;

    A([🔬 Mulai Penelitian]) --> B

    %% === FASE 1: PERSIAPAN DATA ===
    subgraph F1 ["📦 Fase 1 — Persiapan Data & Skema"]
        direction TB
        B["Pengumpulan Dataset HR\n(db.sql: 4 Tabel, ±81 Kolom)"]:::dataClass
        B --> C["Pembuatan Deskripsi Metadata Skema\n(03-schema-description/*.json)\nPer Tabel: nama, deskripsi, kolom, tipe, contoh"]:::processClass
        C --> D["Pembuatan Dataset Pertanyaan\n& Ground Truth SQL\n(growntruth_type_final.txt)"]:::processClass
        D --> E{"Klasifikasi Kesulitan\nKueri SQL"}:::decisionClass
        E --> E1["Easy\n(1 Tabel, SELECT/WHERE dasar)"]:::dataClass
        E --> E2["Medium\n(JOIN 2 Tabel / Agregasi)"]:::dataClass
        E --> E3["Hard\n(JOIN + GROUP BY + HAVING)"]:::dataClass
        E --> E4["Extra/Nested\n(Subquery)"]:::dataClass
    end

    %% === FASE 2: PENGINDEKSAN SPLADE ===
    subgraph F2 ["🔍 Fase 2 — Pengindeksan Skema SPLADE (Offline)"]
        direction TB
        F["Muat Deskripsi Metadata Skema\n(load_schema_items)"]:::processClass
        F --> G["Representasi Teks Dokumen:\n• Tabel: deskripsi tabel\n• Kolom: deskripsi kolom (+deskripsi tabel)"]:::dataClass
        G --> H["Komputasi Vektor SPLADE\n(naver/splade-cocondenser-ensembledistil)\nembed_text() → sparse embedding"]:::processClass
        H --> I[("Vector Store Tersimpan:\ntables.npz, columns.npz, meta.json\n(.vector_store/)")]:::dataClass
    end

    %% === FASE 3: FINE-TUNING MODEL ===
    subgraph F3 ["🤖 Fase 3 — Fine-Tuning Model Llama-3"]
        direction TB
        J["Dataset Pelatihan Text-to-SQL\n(Format: Question → SQL)"]:::dataClass
        J --> K["Memuat Model Base:\nLlama-3-8B-Instruct (GGUF)\nbase-lama3-instruct.gguf"]:::processClass
        K --> L["Konfigurasi LoRA\n(Parameter Efisien untuk CPU)"]:::processClass
        L --> M["Pembentukan Prompt Training:\nSchema + Question → SQL"]:::processClass
        M --> N["Proses Fine-Tuning SFT\n(dengan resume dari checkpoint)"]:::processClass
        N --> O["Penyimpanan Adapter LoRA\n→ Merge ke model GGUF"]:::processClass
        O --> P[("Model Fine-Tuned:\nmerged-llama3-instruct-sql.Q8_0.gguf")]:::dataClass
    end

    %% === FASE 4: RUNTIME INFERENCE ===
    subgraph F4 ["⚙️ Fase 4 — Runtime Inference Pipeline (ask())"]
        direction TB

        subgraph R1 ["Step 1 — Schema Retrieval"]
            Q{"disable_splade?"}:::decisionClass
            Q -- "False (SPLADE Aktif)" --> R["get_splade_candidates()\nBatch Cosine Similarity NumPy\n→ Top-10 Kolom, Top-5 Tabel"]:::processClass
            Q -- "True (Full Schema)" --> S["_load_db_schema_from_db_sql()\n→ Seluruh Kolom & Tabel"]:::processClass
            R --> T["candidates_raw"]:::dataClass
            S --> T
        end

        subgraph R2 ["Step 2 — CoT Query Decomposition"]
            U{"decomp_mode?"}:::decisionClass
            U -- "'llm'" --> V["Few-Shot Prompt → LLM\nHasilkan maks. 4 Langkah Logika"]:::processClass
            V --> V1{"decomp_parse_ok?"}:::decisionClass
            V1 -- "Ya" --> V2["steps = [Langkah 1, ...]"]:::dataClass
            V1 -- "Tidak" --> V3["steps = [] (fallback aman)"]:::dataClass
            U -- "'none'" --> V4["reasoning_trace = None"]:::dataClass
            U -- "'oracle'" --> V6["steps = oracle_steps\n(Ground Truth Langkah)"]:::dataClass
        end

        subgraph R3 ["Step 3 — Prompt Building"]
            W["_filter_allowed_columns_by_db_sql_schema()\nBuang kolom halusinasi"]:::processClass
            W --> X["_compact_schema()\nnama_tabel: kolom_1, kolom_2\n+ -- FK: relasi join"]:::processClass
            X --> Y["_build_sql_prompt()\nSchema + Question + Steps → ### SQL:"]:::processClass
        end

        subgraph R4 ["Step 4 — SQL Generation & Cleaning"]
            Z["_generate_sql()\nLlama-3 Fine-Tuned\nSingle-Pass, temp=0.0, stop=[';']"]:::processClass
            Z --> Z1["_clean_sql(): Ekstrak SELECT, hapus Markdown"]:::processClass
            Z1 --> Z2["_dedup_boolean_conditions(): Hapus WHERE duplikat"]:::processClass
            Z2 --> Z3(["sql_final\n(Kueri SQL Akhir)"]):::outputClass
        end

        T --> W
        V2 --> Y
        V3 --> Y
        V4 --> Y
        V6 --> Y
        Y --> Z
    end

    %% === FASE 5: EVALUASI ===
    subgraph F5 ["📊 Fase 5 — Evaluasi & Analisis Hasil"]
        direction TB
        AA["Jalankan 4 Konfigurasi Ablasi\n(A_base, B_splade, C_decomp, E_both)"]:::processClass
        AA --> AB["Eksekusi SQL Prediksi & Gold\npada Database HR (MySQL/PostgreSQL)"]:::processClass
        AB --> AC["Hitung Metrik Evaluasi per Query"]:::processClass
        AC --> AD["Execution Accuracy (EA)\n(Hasil eksekusi identik?)"]:::evalClass
        AC --> AE["Component F1 Score\n(Precision, Recall, F1 per klausa SQL)"]:::evalClass
        AC --> AF["Schema Validity\n(Tidak ada kolom/tabel fiktif?)"]:::evalClass
        AE --> AE1["F1-TABLE, F1-SELECT\nF1-WHERE, F1-GROUP, F1-ORDER, F1-JOIN"]:::evalClass
        AD --> AG["Analisis per Tingkat Kesulitan\n(Easy / Medium / Hard / Extra)"]:::evalClass
        AE1 --> AG
        AF --> AG
        AG --> AH["Perbandingan Antar Konfigurasi\n(Tabel Ablasi & Grafik)"]:::outputClass
        AH --> AI["Analisis Kesalahan\n(Error Analysis)"]:::outputClass
        AI --> AJ(["Kesimpulan & Rekomendasi"]):::outputClass
    end

    %% Sambungan antar Fase
    E1 & E2 & E3 & E4 --> F
    I --> Q
    P --> Z
    F4 --> AA
    F1 --> F3
```

---

## 3. Penjelasan Setiap Blok Penelitian

---

### 🟦 Blok 1 — Persiapan Data & Skema

```mermaid
flowchart TD
    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef decisionClass fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;

    subgraph B1 ["📦 Blok 1 — Persiapan Data & Skema"]
        direction TB
        S1_A["Pengumpulan Dataset HR\n(db.sql)\n4 Tabel: employee_data, employee_engagement,\ntraining_and_development, recruitment_data"]:::dataClass
        S1_A --> S1_B["Pembuatan Deskripsi Metadata Skema\n(03-schema-description/*.json)\nPer tabel: nama, deskripsi, kolom, tipe, contoh"]:::processClass
        S1_B --> S1_C["Pembuatan Dataset Pertanyaan NL\n& Ground Truth SQL\n(growntruth_type_final.txt)"]:::processClass
        S1_C --> S1_D{"Klasifikasi Tingkat\nKesulitan Kueri"}:::decisionClass
        S1_D --> S1_E1["✅ Easy\n1 Tabel, SELECT/WHERE dasar"]:::dataClass
        S1_D --> S1_E2["🔶 Medium\nJOIN 2 Tabel / Agregasi"]:::dataClass
        S1_D --> S1_E3["🔴 Hard\nJOIN + GROUP BY + HAVING"]:::dataClass
        S1_D --> S1_E4["⚫ Extra\nSubquery / Nested Query"]:::dataClass
    end

    S1_E1 & S1_E2 & S1_E3 & S1_E4 --> OUT_B1[\"Output: Dataset Berlabel Kesulitan\n→ Siap untuk Evaluasi\"]:::dataClass
```

---

### Fase 1 — Persiapan Data & Skema

**Tujuan**: Menyiapkan seluruh bahan baku penelitian sebelum proses komputasi dimulai.

#### 1.1 Dataset HR Database
- **Sumber Data**: Skema database HR relasional dalam berkas `db.sql` yang terdiri dari **4 tabel utama**:
  | Tabel | Deskripsi |
  | :--- | :--- |
  | `employee_data` | Data induk karyawan (demografis, jabatan, departemen, gaji) |
  | `employee_engagement` | Data keterlibatan & kepuasan kerja karyawan |
  | `training_and_development` | Riwayat pelatihan & pengembangan kompetensi karyawan |
  | `recruitment_data` | Data proses rekrutmen & penerimaan karyawan baru |

#### 1.2 Deskripsi Metadata Skema
- Setiap tabel dibuatkan berkas JSON (`03-schema-description/*.json`) yang berisi:
  - Nama tabel dan deskripsi kontekstual tabel.
  - Daftar kolom beserta: nama, tipe data, deskripsi semantis, dan contoh nilai.
- Deskripsi ini digunakan untuk membangun dokumen SPLADE yang kaya makna, bukan hanya nama kolom mentah.

#### 1.3 Dataset Kueri & Ground Truth
- Dibuat kumpulan pertanyaan dalam bahasa alami (*natural language questions*) beserta SQL jawabannya (`growntruth_type_final.txt`).
- Setiap sampel diklasifikasikan ke dalam 4 tingkat kesulitan berdasarkan kompleksitas SQL yang dibutuhkan:

| Tingkat | Karakteristik SQL |
| :--- | :--- |
| **Easy** | 1 tabel, klausa dasar (SELECT, WHERE, ORDER BY, LIMIT), tanpa GROUP BY / subquery |
| **Medium** | JOIN 2 tabel ATAU agregasi (COUNT, SUM, AVG, MAX, MIN) |
| **Hard** | Kombinasi JOIN + GROUP BY + HAVING / agregasi bertingkat |
| **Extra** | Subquery bersarang (IN SELECT, WHERE col = SELECT MAX...) |

---

### 🟦 Blok 2 — Pengindeksan Skema SPLADE

```mermaid
flowchart TD
    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;

    subgraph B2 ["🔍 Blok 2 — Pengindeksan Skema SPLADE (Offline, Satu Kali)"]
        direction TB
        S2_A["Input: 03-schema-description/*.json"]:::dataClass
        S2_A --> S2_B["load_schema_items()\nBentuk teks dokumen per tabel & kolom\n(only_description=True)"]:::processClass
        S2_B --> S2_C["Teks Tabel: deskripsi_tabel\nTeks Kolom: deskripsi_kolom + deskripsi_tabel"]:::dataClass
        S2_C --> S2_D["embed_text()\nnaver/splade-cocondenser-ensembledistil\nReLU(logits).sum(dim=0)"]:::processClass
        S2_D --> S2_E["Sparse Embedding Vectors\n(Shape: [N_tabel, Vocab], [N_kolom, Vocab])"]:::dataClass
        S2_E --> S2_F["build_and_save_vector_store()\nSimpan ke .vector_store/"]:::processClass
        S2_F --> S2_G[("tables.npz\ncolumns.npz\nmeta.json")]:::dataClass
    end
```

---

### Fase 2 — Pengindeksan Skema SPLADE (Offline, Satu Kali)

**Tujuan**: Membangun representasi vektor *sparse* dari seluruh skema database agar sistem dapat melakukan pencarian berbasis makna (*semantic retrieval*) secara efisien saat runtime.

**Alat**: `pre-processing-model/04-text_indexing.py`

| Langkah | Detail |
| :--- | :--- |
| **Muat Metadata** | `load_schema_items()` membaca seluruh JSON deskripsi, menghasilkan dokumen teks per tabel dan per kolom |
| **Bentuk Teks Dokumen** | Mode `only_description=True`: teks kolom = `deskripsi_kolom. deskripsi_tabel` |
| **Komputasi Embedding** | `embed_text()` memanggil model BERT-MLM SPLADE (`naver/splade-cocondenser-ensembledistil`) → `ReLU(logits).sum(dim=0)` menghasilkan vektor sparse |
| **Simpan ke Disk** | `build_and_save_vector_store()` menyimpan `tables.npz`, `columns.npz`, `meta.json` ke folder `.vector_store/` |

> **Catatan**: Fase ini hanya dijalankan **sekali** sebelum inferensi. Hasilnya digunakan berulang kali oleh pipeline runtime tanpa perlu komputasi ulang.

---

### 🟦 Blok 3 — Fine-Tuning Model Llama-3

```mermaid
flowchart TD
    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef decisionClass fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef modelClass fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;

    subgraph B3 ["🤖 Blok 3 — Fine-Tuning Model Bahasa (Llama-3)"]
        direction TB
        S3_A["Dataset Training\nFormat: Question → SQL\n(pasangan NL–SQL domain Text-to-SQL)"]:::dataClass
        S3_A --> S3_B["Muat Model Dasar\nLlama-3-8B-Instruct\n(base-lama3-instruct.gguf)"]:::processClass
        S3_B --> S3_C["Konfigurasi LoRA\n(Low-Rank Adaptation, efisiensi CPU)"]:::processClass
        S3_C --> S3_D["Pembentukan Prompt Training:\nSchema + ### Question + ### SQL:"]:::processClass
        S3_D --> S3_E["Supervised Fine-Tuning\n(SFTTrainer)"]:::processClass
        S3_E --> S3_F{"Checkpoint\nTersedia?"}:::decisionClass
        S3_F -- "Ya" --> S3_G["Lanjutkan dari Checkpoint"]:::processClass
        S3_F -- "Tidak" --> S3_H["Mulai Pelatihan Baru"]:::processClass
        S3_G --> S3_I["Simpan Adapter LoRA"]:::processClass
        S3_H --> S3_I
        S3_I --> S3_J["Merge LoRA ke Model Dasar"]:::processClass
        S3_J --> S3_K[("Model Fine-Tuned:\nmerged-llama3-instruct-sql.Q8_0.gguf")]:::modelClass
    end
```

---

### Fase 3 — Fine-Tuning Model Bahasa (Llama-3)

**Tujuan**: Melatih model Llama-3-8B-Instruct agar mampu menghasilkan kueri SQL yang valid berdasarkan konteks skema dan pertanyaan pengguna.

| Langkah | Detail |
| :--- | :--- |
| **Model Dasar** | `base-lama3-instruct.gguf` (Llama-3-8B-Instruct, quantized) |
| **Metode** | Supervised Fine-Tuning (SFT) dengan LoRA (*Low-Rank Adaptation*) untuk efisiensi CPU |
| **Format Prompt Training** | `[Skema] ### Question: [pertanyaan] ### SQL: [jawaban]` |
| **Dataset** | Pasangan (pertanyaan, SQL) domain Text-to-SQL |
| **Hasil** | Adapter LoRA di-merge ke model dasar → `merged-llama3-instruct-sql.Q8_0.gguf` |

---

### 🟦 Blok 4 — Runtime Inference Pipeline

```mermaid
flowchart TD
    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef decisionClass fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef outputClass fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;

    INPUT_Q[/"Pertanyaan Pengguna\n(Bahasa Alami)"/]:::dataClass

    subgraph B4 ["⚙️ Blok 4 — Runtime Inference Pipeline (ask())"]
        direction TB

        subgraph S4R ["Step 1 — Schema Retrieval"]
            R_DEC{"disable_splade?"}:::decisionClass
            R_DEC -- "False\n(SPLADE Aktif)" --> R_SPLADE["get_splade_candidates()\nBatch Cosine Similarity NumPy\n→ Top-10 Kolom, Top-5 Tabel"]:::processClass
            R_DEC -- "True\n(Full Schema)" --> R_FULL["_load_db_schema_from_db_sql()\n→ Seluruh Kolom & Tabel"]:::processClass
            R_SPLADE --> R_OUT["candidates_raw"]:::dataClass
            R_FULL --> R_OUT
        end

        subgraph S4D ["Step 2 — CoT Query Decomposition"]
            D_DEC{"decomp_mode?"}:::decisionClass
            D_DEC -- "'llm'" --> D_LLM["Few-Shot Prompt\n→ LLM Hasilkan Langkah Logis"]:::processClass
            D_LLM --> D_VAL{"decomp_parse_ok?"}:::decisionClass
            D_VAL -- "Ya" --> D_OK["steps = [Langkah 1, 2, ...]"]:::dataClass
            D_VAL -- "Tidak" --> D_FB["steps = [] (fallback)"]:::dataClass
            D_DEC -- "'none'" --> D_NONE["reasoning_trace = None"]:::dataClass
            D_DEC -- "'oracle'" --> D_ORC["steps = oracle_steps"]:::dataClass
        end

        subgraph S4P ["Step 3 — Prompt Building"]
            P1["_filter_allowed_columns_by_db_sql_schema()\nBuang kolom halusinasi"]:::processClass
            P1 --> P2["_compact_schema()\nnama_tabel: kolom_1, kolom_2\n+ -- FK: relasi"]:::processClass
            P2 --> P3["_build_sql_prompt()\nSchema + Question + Steps → ### SQL:"]:::processClass
        end

        subgraph S4G ["Step 4 — SQL Generation & Cleaning"]
            G1["_generate_sql()\nLlama-3 Fine-Tuned\nSingle-Pass, temp=0.0, stop=[';']"]:::processClass
            G1 --> G2["_clean_sql()\nEkstrak SELECT, hapus Markdown"]:::processClass
            G2 --> G3["_dedup_boolean_conditions()\nHapus WHERE duplikat (depth-aware)"]:::processClass
            G3 --> G4(["sql_final"]):::outputClass
        end

        R_OUT --> P1
        D_OK --> P3
        D_FB --> P3
        D_NONE --> P3
        D_ORC --> P3
        P3 --> G1
    end

    INPUT_Q --> S4R
    INPUT_Q --> S4D
    INPUT_Q -.-> P3
```

---

### Fase 4 — Runtime Inference Pipeline

**Tujuan**: Menerjemahkan pertanyaan pengguna menjadi kueri SQL melalui pipeline modular yang dapat dikonfigurasi untuk keperluan uji ablasi.

**Alat**: `resoning_and_inference/01-query_under_standing - query decomp.py` — fungsi `ask()`

Pipeline terdiri dari 4 langkah berurutan:

#### Step 1 — Schema Retrieval
Memilih subset kolom & tabel yang relevan dari skema penuh.
- **SPLADE aktif** (`disable_splade=False`): Menghitung *batch cosine similarity* antara vektor pertanyaan dengan vektor skema → Top-10 kolom dari Top-5 tabel.
- **Full Schema** (`disable_splade=True`): Mengambil seluruh kolom dari `db.sql` secara langsung.

#### Step 2 — CoT Query Decomposition
Membangun jejak penalaran (*reasoning trace*) untuk membimbing model SQL.

| Mode | Mekanisme | Konfigurasi |
| :--- | :--- | :--- |
| `"llm"` | Few-shot prompt → LLM hasilkan maks. 4 langkah logis | `C_decomp`, `E_both` |
| `"none"` | Lewati dekomposisi, `reasoning_trace = None` | `A_base`, `B_splade` |
| `"oracle"` | Langkah = langkah ideal buatan manusia | *(mode upper-bound)* |

#### Step 3 — Prompt Building
Merakit prompt SQL akhir:
1. **Filter kolom**: Buang kolom fiktif yang tidak ada di `db.sql`.
2. **Format skema ringkas**: `nama_tabel: kolom_1, kolom_2, ... -- FK: relasi_join`.
3. **Gabungkan**: `Skema + ### Question + ### Steps (jika ada) + ### SQL:`.

#### Step 4 — SQL Generation & Cleaning
1. **Generasi**: Model Llama-3 fine-tuned menghasilkan SQL (*single-pass*, `temperature=0.0`).
2. **`_clean_sql()`**: Ekstrak mulai `SELECT`, hapus Markdown, pastikan diakhiri `;`.
3. **`_dedup_boolean_conditions()`**: Hapus kondisi `WHERE` duplikat secara *depth-aware*.

---

### 🟦 Blok 5 — Evaluasi & Analisis Hasil

```mermaid
flowchart TD
    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef evalClass fill:#fce4ec,stroke:#c62828,stroke-width:2px;
    classDef outputClass fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;

    subgraph B5 ["📊 Blok 5 — Evaluasi & Analisis Hasil"]
        direction TB
        E1["Jalankan 4 Konfigurasi Ablasi:\nA_base, B_splade, C_decomp, E_both"]:::processClass
        E1 --> E2["Eksekusi SQL Prediksi & Gold SQL\npada Database HR (MySQL / PostgreSQL)"]:::processClass
        E2 --> E3["Hitung Metrik per Query"]:::processClass

        E3 --> M1["Execution Accuracy (EA)\nHasil eksekusi identik?"]:::evalClass
        E3 --> M2["Component F1 Score\n(Precision, Recall, F1)"]:::evalClass
        E3 --> M3["Schema Validity\nAda kolom/tabel fiktif?"]:::evalClass

        M2 --> M2_sub["F1-TABLE, F1-SELECT\nF1-WHERE, F1-GROUP\nF1-ORDER, F1-JOINON"]:::evalClass

        M1 --> AGG["Agregasi per Tingkat Kesulitan\n(Easy / Medium / Hard / Extra)"]:::evalClass
        M2_sub --> AGG
        M3 --> AGG

        AGG --> R1["Perbandingan Antar Konfigurasi\n(Tabel Ablasi & Grafik)"]:::outputClass
        R1 --> R2["Analisis Kesalahan\n(Error Analysis)"]:::outputClass
        R2 --> R3(["Kesimpulan & Rekomendasi"]):::outputClass
    end
```

---

### Fase 5 — Evaluasi & Analisis Hasil

**Tujuan**: Mengukur dan membandingkan performa setiap konfigurasi secara kuantitatif dan kualitatif.

**Alat**: `evaluasi-growntruth/evaluasi_growntruth_type.py`

#### 5.1 Desain Eksperimen Ablasi

Penelitian ini menggunakan desain uji ablasi (*ablation study*) dengan 4 konfigurasi utama. Setiap konfigurasi hanya mengubah satu atau dua komponen agar pengaruh masing-masing modul dapat diukur secara adil:

| Kode | `use_splade` | `decomp_mode` | Interpretasi |
| :--- | :---: | :---: | :--- |
| **`A_base`** | ✗ | `none` | Baseline murni: seluruh skema, tanpa CoT |
| **`B_splade`** | ✓ | `none` | Kontribusi SPLADE saja |
| **`C_decomp`** | ✗ | `llm` | Kontribusi CoT saja |
| **`E_both`** | ✓ | `llm` | Pipeline penuh: SPLADE + CoT |

> **Catatan**: Konfigurasi kontrol prompt (`D_control` dan `F_control_splade`) telah dihapus dari pipeline utama sehingga pengujian ablasi berfokus secara ketat pada 4 konfigurasi ortogonal inti.

#### 5.2 Metrik Evaluasi

| Metrik | Deskripsi | Implementasi |
| :--- | :--- | :--- |
| **Execution Accuracy (EA)** | Apakah hasil eksekusi SQL prediksi identik dengan hasil SQL gold? | `try_execution_accuracy_mysql()` / `try_execution_accuracy_postgres()` |
| **Component F1 Score** | Precision, Recall, F1 per komponen klausa SQL | `extract_components()` + `prf1()` |
| **Schema Validity** | Apakah SQL tidak mengandung tabel/kolom fiktif? | `validate_sql_schema()` |

**Sub-metrik Component F1**:
- `F1-TABLE`: Ketepatan memilih tabel yang digunakan
- `F1-SELECT`: Ketepatan ekspresi pada klausa SELECT
- `F1-WHERE`: Ketepatan kondisi filter
- `F1-GROUP`: Ketepatan pengelompokan GROUP BY
- `F1-ORDER`: Ketepatan pengurutan ORDER BY
- `F1-JOINON`: Ketepatan kondisi join antar tabel

#### 5.3 Stratifikasi Analisis
Seluruh metrik dihitung secara agregat **dan** per tingkat kesulitan (Easy / Medium / Hard / Extra) untuk mengidentifikasi:
- Di tingkat kesulitan mana CoT paling berpengaruh?
- Di tingkat kesulitan mana SPLADE paling berpengaruh?
- Apakah pipeline penuh (`E_both`) selalu lebih baik dari komponen tunggal?

---

## 4. Ringkasan Hubungan Antar Komponen Penelitian

```mermaid
graph LR
    classDef data fill:#fff3e0,stroke:#f57c00
    classDef tool fill:#e1f5fe,stroke:#0288d1
    classDef model fill:#f3e5f5,stroke:#7b1fa2
    classDef result fill:#fce4ec,stroke:#c62828

    DB[("db.sql\n(Skema HR)")]:::data
    DESC[("03-schema-description/\n(Metadata JSON)")]:::data
    GT[("growntruth_type_final.txt\n(Ground Truth SQL)")]:::data

    SPLADE_IDX["04-text_indexing.py\n(Pengindeks SPLADE)"]:::tool
    FINETUNE["Fine-Tuning LoRA\n(SFT Trainer)"]:::tool
    PIPELINE["01-query_understanding.py\n(Runtime Pipeline)"]:::tool
    EVAL["evaluasi_growntruth_type.py\n(Evaluator)"]:::tool

    VS[("Vector Store\n(.vector_store/)")]:::data
    LLM[("merged-llama3-instruct-sql\n.Q8_0.gguf")]:::model

    DB --> SPLADE_IDX
    DESC --> SPLADE_IDX
    SPLADE_IDX --> VS

    DB --> FINETUNE
    FINETUNE --> LLM

    VS --> PIPELINE
    LLM --> PIPELINE
    DB --> PIPELINE

    PIPELINE --> PRED["SQL Prediksi"]:::result
    GT --> EVAL
    PRED --> EVAL
    DB --> EVAL

    EVAL --> METRICS["EA, F1, Schema Validity\n(per konfigurasi & kesulitan)"]:::result
```

---

## 5. Alat & Teknologi yang Digunakan

| Komponen | Teknologi / Library |
| :--- | :--- |
| **Model Bahasa** | Llama-3-8B-Instruct (GGUF, `llama-cpp-python`) |
| **Schema Retrieval** | SPLADE (`naver/splade-cocondenser-ensembledistil`, HuggingFace `transformers`) |
| **Vector Store** | NumPy `.npz` (sparse embedding matrix) |
| **Fine-Tuning** | LoRA + SFTTrainer (Hugging Face `trl`, `peft`) |
| **Evaluasi Eksekusi** | MySQL (`pymysql` / `mysql-connector`), PostgreSQL (`psycopg2`) |
| **Parsing SQL** | Regex-based component extractor (`extract_components`) |
| **Bahasa Pemrograman** | Python 3.10+ |
| **Database HR** | MySQL / PostgreSQL (`llm_text_to_sql`) |
