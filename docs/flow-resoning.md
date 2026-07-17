flowchart TB

    %% Definisi Style

    classDef fileClass fill:#f9f9f9,stroke:#333,stroke-width:2px;

    classDef processClass fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;

    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px;

    classDef decisionClass fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;



    %% Bagian 1: Text Indexing Pipeline

    subgraph TextIndexing ["Pre-Processing & Text Indexing (04-text_indexing.py)"]

        direction TB

        SD[Schema Descriptions JSON]:::dataClass --> LSI(Load Schema Items\nParser Tabel & Kolom):::processClass

        LSI --> SPLADE_EMB(SPLADE Embedding Model\n'naver/splade-cocondenser-ensembledistil'):::processClass

        SPLADE_EMB --> VS[(Vector Store\nTables.npz, Columns.npz, Meta.json)]:::dataClass

    end



    %% Bagian 2: Query Understanding & Inference

    subgraph QueryUnderstanding ["Reasoning & Inference Pipeline (01-query_under_standing.py)"]

        direction TB

        InputQuery[/User Natural Language Query/]:::dataClass --> RETRIEVAL(SPLADE Vector Search):::processClass



        VS -.-> |Load Embeddings| RETRIEVAL

        RETRIEVAL --> |Cosine Similarity Scoring| TOP_K[Top-K Relevant\nTables & Columns]:::dataClass



        TOP_K --> PROMPT_BUILDER(Prompt & Context Builder):::processClass



        subgraph LLM_Generation ["LLM Constrained Generation (Llama.cpp)"]

            direction TB

            GRAMMAR[JSON Grammar Schema Definition]:::dataClass -.-> LLM_REASONING

            PROMPT_BUILDER --> LLM_REASONING(LLM Reasoning Phase\nChain-of-Thought):::processClass

            LLM_REASONING --> REASONING_JSON[{Reasoning Trace JSON\nIntent, Tables, Columns, Joins}]:::dataClass

            REASONING_JSON --> SQL_GEN(LLM SQL Generation Phase):::processClass

            SQL_GEN --> DRAFT_SQL[/Draft SQL/]:::dataClass

        end



        DRAFT_SQL --> AST_VALIDATOR(AST Validator & SQL Parser\nvia sqlglot):::processClass



        DB_SQL[(db.sql)]:::dataClass -.-> |Extract Schema &\nForeign Keys| AST_VALIDATOR



        AST_VALIDATOR --> CHECK{Apakah Valid\nSesuai Schema?}:::decisionClass



        CHECK -- Tidak Valid --> RETRY_HINT(Schema Guidance / Hint Generator\nKoreksi Kolom/Tabel Salah):::processClass

        RETRY_HINT --> |Feedback & Retry| SQL_GEN



        CHECK -- Valid --> FINAL_SQL([Final Validated SQL]):::dataClass

    end



    %% Relasi antar Subgraph

    TextIndexing ~~~ QueryUnderstanding
