flowchart TD

    A([Mulai]) --> B[Menentukan Path Model, Dataset, dan Direktori Output]



    subgraph PM["Persiapan Model dan Tokenizer"]

        B --> C[Memuat Model Causal Language Model ke CPU]

        C --> D[Memuat Tokenizer]

        D --> E{Tokenizer Memiliki Pad Token?}

        E -- Tidak --> F[Menambahkan Pad Token Khusus]

        F --> G[Menyesuaikan Ukuran Token Embedding Model]

        G --> H[Mengatur Padding ke Sisi Kanan]

        E -- Ya --> H

    end



    subgraph KP["Konfigurasi LoRA"]

        H --> I[Mengatur Parameter LoRA untuk CPU]

        I --> J[Menerapkan LoRA ke dalam Model]

    end



    subgraph PD["Persiapan Dataset"]

        J --> K[Memuat Dataset Training dan Validation Format Parquet]

        K --> L[Membentuk Prompt dari Pertanyaan dan SQL]

        L --> M[Menerapkan Pra-pemrosesan dan Menghapus Kolom yang Tidak Digunakan]

    end



    subgraph KT["Konfigurasi Pelatihan"]

        M --> N[Membuat Custom Callback untuk Mencatat Riwayat Loss]

        N --> O[Mengatur Training Arguments pada CPU]

        O --> P[Menginisialisasi SFTTrainer]

    end



    subgraph PT["Proses Pelatihan"]

        P --> Q[Memeriksa Direktori Output untuk Checkpoint]

        Q --> R{Checkpoint Tersedia?}



        R -- Ya --> S[Mengurutkan Checkpoint dan Memilih Checkpoint Terakhir]

        S --> T[Melanjutkan Pelatihan dari Checkpoint Terakhir]



        R -- Tidak --> U[Memulai Pelatihan Baru]

    end



    subgraph PH["Penyimpanan Model"]

        T --> V[Menyimpan Adapter LoRA ke Direktori Akhir]

        U --> V

    end



    V --> W([Selesai])