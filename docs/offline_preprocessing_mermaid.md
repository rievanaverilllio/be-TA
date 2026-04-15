# Offline Preprocessing — Mermaid Diagram

```mermaid
flowchart LR
  A[Database Schema
(`pre-processing-model/02-schema-database/*.json`)]
  B[Schema Descriptions
(`pre-processing-model/03-schema-description/*.json`)]

  subgraph TEXT_INDEXING
    C[Text Indexing (SPLADE)
`04-text_indexing.py`
`load_schema_items()`]
    D[Embeddings (SPLADE)
`embed_text()` / `search_schema_splade()`]
  end

  I[Vector Store (Persist)
`.vector_store/` SPLADE embeddings]

  %% flows
  A --> C
  B --> C
  C --> D
  D --> I

  %% hints
  click C "file://D:/Vann/TA (SKRIPSI)/Project/text2sql-cot/pre-processing-model/04-text_indexing.py" "Open text_indexing"
```

---

Mapping singkat (node → file / fungsi):
- Database Schema: `pre-processing-model/02-schema-database/*.json` (sumber skema)
- Schema Descriptions: `pre-processing-model/03-schema-description/*.json` (digunakan untuk teks & validasi)
- Text Indexing (SPLADE): `pre-processing-model/04-text_indexing.py` → `load_schema_items()`
- Embeddings (SPLADE): `04-text_indexing.py` → `embed_text()`, `search_schema_splade()`; persist via `build_and_save_vector_store()`

Catatan penting:
- Vektor SPLADE sekarang bisa dipersist (jalankan: `python pre-processing-model/04-text_indexing.py --save-store pre-processing-model/.vector_store`).
- Runtime (query → load vector store → pra-seleksi tabel LLM → ranking kolom → SQL gen) konsumsinya ada di `resoning_and_inference/01-query_under_standing.py`.
- Fallback: jika folder `.vector_store` tidak ada, sistem menghitung embeddings on-the-fly agar kompatibel.

---

Contoh load di runtime:

```python
import importlib.util, sys
spec = importlib.util.spec_from_file_location("text_indexing_module", r"pre-processing-model/04-text_indexing.py")
mod = importlib.util.module_from_spec(spec); sys.modules["text_indexing_module"] = mod; spec.loader.exec_module(mod)
store = mod.load_vector_store(r"pre-processing-model/.vector_store")
```

Untuk regenerasi store:

```powershell
python "pre-processing-model/04-text_indexing.py" --save-store "pre-processing-model/.vector_store"
```
