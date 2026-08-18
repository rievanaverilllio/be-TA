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
        RETRIEVAL --> |Cosine Similarity Scoring| TOP_K[Top-K Candidate\nTables & Columns]:::dataClass

        TOP_K --> PROMPT_BUILDER_1(Reasoning Context Builder\nLoads Schema Descriptions):::processClass

        subgraph LLM_Reasoning_Phase ["Phase 1: LLM Reasoning (CoT)"]
            direction TB
            GRAMMAR[JSON Grammar Schema Definition]:::dataClass -.-> LLM_REASONING
            PROMPT_BUILDER_1 --> LLM_REASONING(LLM Reasoning & Planning\nChain-of-Thought):::processClass
            LLM_REASONING --> REASONING_JSON[{Reasoning Trace JSON\n- Intent\n- required_tables\n- selected_columns\n- join_needed\n- nested_needed\n- nested_pattern}]:::dataClass
        end

        subgraph Pipeline_Routing ["Context Normalization Routing"]
            direction TB
            NORM_CHECK{Cek Reasoning Flags}:::decisionClass
            NORM_CHECK --> |join_needed=True| JOIN_MODE(Normalize Join Context\nInject Foreign Keys):::processClass
            NORM_CHECK --> |nested_needed=True| NESTED_MODE(Normalize Nested Context\nAnalyze Subquery Pattern):::processClass
            NORM_CHECK --> |No Join/Nested| NO_JOIN_MODE(Normalize No-Join Context):::processClass
        end

        REASONING_JSON --> NORM_CHECK

        subgraph LLM_SQL_Generation ["Phase 2: LLM SQL Generation & Self-Correction"]
            direction TB
            PROMPT_BUILDER_2(SQL Prompt Builder):::processClass
            
            JOIN_MODE --> PROMPT_BUILDER_2
            NESTED_MODE --> PROMPT_BUILDER_2
            NO_JOIN_MODE --> PROMPT_BUILDER_2

            PROMPT_BUILDER_2 --> SQL_GEN(LLM SQL Generation Phase):::processClass
            SQL_GEN --> DRAFT_SQL[/Draft SQL/]:::dataClass
            
            DRAFT_SQL --> AST_VALIDATOR(AST Validator & SQL Parser\nvia sqlglot):::processClass
            DB_SQL[(db.sql)]:::dataClass -.-> |Extract Schema &\nForeign Keys| AST_VALIDATOR
            
            AST_VALIDATOR --> CHECK{Apakah Valid?\n- Syntax Error?\n- Unknown Columns?\n- Missing Joins/Subquery?}:::decisionClass
            
            CHECK -- Tidak Valid --> RETRY_HINT(Schema Guidance / Hint Generator\nKoreksi Kesalahan):::processClass
            RETRY_HINT --> |Feedback & Retry (Max 3x)| SQL_GEN
        end

        CHECK -- Valid --> FINAL_SQL([Final Validated SQL]):::dataClass
    end

    %% Relasi antar Subgraph
    TextIndexing ~~~ QueryUnderstanding
