# Diagram Alur Penelitian (Versi Mudah Dibaca)

Dipecah menjadi 2 gambar agar tidak padat: **Gambar 1** (persiapan offline) dan **Gambar 2** (runtime & evaluasi). Setiap tahap diberi nomor, dan warna konsisten di kedua gambar.

**Legenda warna:** hijau = SPLADE, biru = fine-tuning, kuning = CoT, pink/ungu = prompt, merah = generasi SQL, silinder = data/artefak.

---

## Gambar 1. Tahap Persiapan (Offline)

```mermaid
flowchart LR
    classDef term fill:#ffd6e7,stroke:#000,stroke-width:2px,color:#000;
    classDef proc fill:#fff,stroke:#000,stroke-width:1.5px,color:#000;
    classDef blue fill:#4da6ff,stroke:#000,stroke-width:1.5px,color:#000;
    classDef green fill:#99ff33,stroke:#000,stroke-width:1.5px,color:#000;
    classDef dbWhite fill:#fff,stroke:#000,stroke-width:1.5px,color:#000;
    classDef dbBlue fill:#4da6ff,stroke:#000,stroke-width:1.5px,color:#000;
    classDef dbGreen fill:#99ff33,stroke:#000,stroke-width:1.5px,color:#000;

    subgraph T1["① Data & Schema Preparation"]
        direction TB
        S([Start]):::term
        DS[(HR Database)]:::dbWhite
        MD[Schema Metadata<br/>Description]:::proc
        SP[(Spider<br/>Dataset)]:::dbWhite
        TR[(Training<br/>Dataset)]:::dbWhite
        TS[(Test Set<br/>Question, Gold SQL<br/>& Difficulty Label)]:::dbWhite
        S --> DS --> MD
        SP --> TR
    end

    subgraph T2["② Schema Indexing"]
        direction TB
        A1[SPLADE Sparse<br/>Embedding]:::green
        A2[(Vector Store)]:::dbGreen
        A1 --> A2
    end

    subgraph T3["③ Fine-Tuning Model"]
        direction TB
        B1[Load Llama-3-8B-Instruct<br/>& Tokenizer]:::proc
        B2[LoRA Configuration]:::proc
        B3[SFT Training<br/>with Checkpoint Resume]:::blue
        B4[Save & Merge<br/>LoRA Adapter]:::proc
        B5[(Fine-Tuned<br/>Model GGUF)]:::dbBlue
        B1 --> B2 --> B3 --> B4 --> B5
    end

    OUT([To Figure 2]):::term

    MD --> A1
    TR --> B1
    A2 --> OUT
    B5 --> OUT
    TS --> OUT

    style T1 stroke:#000,stroke-width:1.5px,stroke-dasharray:5 5,fill:#fff
    style T2 stroke:#000,stroke-width:1.5px,stroke-dasharray:5 5,fill:#fff
    style T3 stroke:#000,stroke-width:1.5px,stroke-dasharray:5 5,fill:#fff
```

---

## Gambar 2. Tahap Runtime & Evaluasi

```mermaid
flowchart LR
    classDef term fill:#ffd6e7,stroke:#000,stroke-width:2px,color:#000;
    classDef proc fill:#fff,stroke:#000,stroke-width:1.5px,color:#000;
    classDef yellow fill:#fff200,stroke:#000,stroke-width:1.5px,color:#000;
    classDef green fill:#99ff33,stroke:#000,stroke-width:1.5px,color:#000;
    classDef blue fill:#4da6ff,stroke:#000,stroke-width:1.5px,color:#000;
    classDef pink fill:#ff80d5,stroke:#000,stroke-width:1.5px,color:#000;
    classDef red fill:#ff5050,stroke:#000,stroke-width:1.5px,color:#000;
    classDef dbWhite fill:#fff,stroke:#000,stroke-width:1.5px,color:#000;
    classDef dbGreen fill:#99ff33,stroke:#000,stroke-width:1.5px,color:#000;
    classDef dbBlue fill:#4da6ff,stroke:#000,stroke-width:1.5px,color:#000;

    IN1([From Figure 1]):::term
    VS[(Vector Store)]:::dbGreen
    FM[(Fine-Tuned<br/>Model)]:::dbBlue
    TS[(Test Set)]:::dbWhite

    subgraph T4["④ Runtime Fusion"]
        direction TB
        Q[/User Question/]:::proc
        R1[Schema Retrieval<br/>Top-K Table & Column]:::green
        R2[Few-Shot CoT<br/>Query Decomposition]:::yellow
        R3[Prompt Building<br/>Schema + Question + Steps]:::pink
        Q --> R1 --> R3
        Q --> R2 --> R3
    end

    subgraph T5["⑤ SQL Generation"]
        direction TB
        G1[SQL Generation]:::red
        G2[SQL Cleaning &<br/>Deduplication]:::proc
        G3[(Predicted SQL)]:::dbWhite
        G1 --> G2 --> G3
    end

    subgraph T6["⑥ Evaluation"]
        direction TB
        E1[Execute Predicted & Gold SQL<br/>on HR Database]:::proc
        E2["Metrics<br/>Execution Accuracy, Component F1,<br/>Precision, Recall, Schema Validity"]:::proc
        E3[Analysis per<br/>Difficulty Level]:::proc
        E4[Compare Ablation Configs<br/>A-Base, B-SPLADE, C-Decomp, E-Both]:::proc
        E5[Best Configuration]:::proc
        E6([End]):::term
        E1 --> E2 --> E3 --> E4 --> E5 --> E6
    end

    IN1 --> VS
    IN1 --> FM
    IN1 --> TS
    VS --> R1
    R3 --> G1
    FM --> G1
    G3 --> E1
    TS -. Gold SQL .-> E1

    style T4 stroke:#000,stroke-width:1.5px,stroke-dasharray:5 5,fill:#fff
    style T5 stroke:#000,stroke-width:1.5px,stroke-dasharray:5 5,fill:#fff
    style T6 stroke:#000,stroke-width:1.5px,stroke-dasharray:5 5,fill:#fff
```
