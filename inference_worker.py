#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inference_worker.py

Script subprocess terpisah untuk menjalankan satu job inferensi Text2SQL.
Dijalankan oleh api_server.py sebagai child process yang terisolasi.

Keunggulan utama:
- Jika terjadi crash C-level (GGML_ASSERT dari llama.cpp), hanya child process ini
  yang mati. API server induk tetap hidup dan dapat mendeteksi crash via exit code != 0.
- Setiap job mendapat konteks model yang bersih (tidak ada state dari job sebelumnya).

Input  : JSON dari stdin { query, top_k, limit, use_vector_store }
Output : JSON ke stdout  { status: "ok"|"error", result: {...} | error: "..." }
"""

import json
import sys
import traceback
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REASONING_MODULE_PATH = (
    BASE_DIR / "resoning_and_inference" / "01-query_under_standing - query decomp.py"
)
if not REASONING_MODULE_PATH.exists():
    REASONING_MODULE_PATH = (
        BASE_DIR / "resoning_and_inference" / "01-query_under_standing - cot resoning.py"
    )


def load_reasoning_module():
    """Muat modul reasoning secara dinamis dengan semua override path."""
    import importlib.util

    if not REASONING_MODULE_PATH.exists():
        raise FileNotFoundError(
            f"Modul reasoning tidak ditemukan: {REASONING_MODULE_PATH}"
        )

    module_name = "text2sql_cot_reasoning_module"
    spec = importlib.util.spec_from_file_location(module_name, str(REASONING_MODULE_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal buat import spec: {REASONING_MODULE_PATH}")

    module = importlib.util.module_from_spec(spec)
    if str(REASONING_MODULE_PATH.parent) not in sys.path:
        sys.path.insert(0, str(REASONING_MODULE_PATH.parent))
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # ── Override path MODEL_PATH ────────────────────────────────────────
    if hasattr(module, "MODEL_PATH") and not module.MODEL_PATH.exists():
        candidate = BASE_DIR / "gguf-van" / "merged-llama3-instruct-sql.Q8_0.gguf"
        if candidate.exists():
            module.MODEL_PATH = candidate
            print(f"[worker] MODEL_PATH -> {module.MODEL_PATH}", file=sys.stderr)

    # ── Override DB_SQL_PATH ────────────────────────────────────────────
    if hasattr(module, "DB_SQL_PATH") and not module.DB_SQL_PATH.exists():
        candidate = BASE_DIR / "db.sql"
        if candidate.exists():
            module.DB_SQL_PATH = candidate

    # ── Override VECTOR_STORE_DIR ───────────────────────────────────────
    if hasattr(module, "VECTOR_STORE_DIR") and not module.VECTOR_STORE_DIR.exists():
        candidate = BASE_DIR / "vector_store 20260527"
        if candidate.exists():
            module.VECTOR_STORE_DIR = candidate
            print(f"[worker] VECTOR_STORE_DIR -> {module.VECTOR_STORE_DIR}", file=sys.stderr)

    # ── Override SCHEMA_DESC_DIR ────────────────────────────────────────
    if hasattr(module, "SCHEMA_DESC_DIR") and not module.SCHEMA_DESC_DIR.exists():
        candidate = BASE_DIR / "pre-processing-model" / "03-schema-description"
        if candidate.exists():
            module.SCHEMA_DESC_DIR = candidate

    # ── Override TEXT_INDEXING_PATH ─────────────────────────────────────
    if hasattr(module, "TEXT_INDEXING_PATH") and not module.TEXT_INDEXING_PATH.exists():
        candidate = BASE_DIR / "pre-processing-model" / "04-text_indexing.py"
        if candidate.exists():
            module.TEXT_INDEXING_PATH = candidate

    return module


def main():
    # ── Baca input dari stdin ───────────────────────────────────────────
    try:
        raw_input = sys.stdin.read()
        params = json.loads(raw_input)
    except Exception as e:
        print(json.dumps({"status": "error", "error": f"Gagal baca stdin: {e}"}))
        sys.exit(1)

    query: str = params.get("query", "")
    mode: str = params.get("mode", "qd_splade")
    top_k: int = params.get("top_k", 10)
    limit: int = params.get("limit", 5)
    use_vector_store: bool = params.get("use_vector_store", True)

    mode_flags = {
        "qd_splade":   {"disable_splade": False, "decomp_mode": "llm"},
        "only_qd":     {"disable_splade": True,  "decomp_mode": "llm"},
        "only_splade": {"disable_splade": False, "decomp_mode": "none"},
        "baseline":    {"disable_splade": True,  "decomp_mode": "none"},
    }
    flags = mode_flags.get(mode, mode_flags["qd_splade"])

    if not query.strip():
        print(json.dumps({"status": "error", "error": "Query kosong"}))
        sys.exit(1)

    # ── Muat modul & jalankan inferensi ────────────────────────────────
    try:
        module = load_reasoning_module()
    except Exception as e:
        print(json.dumps({
            "status": "error",
            "error": f"Gagal memuat modul reasoning: {e}",
            "traceback": traceback.format_exc(),
        }))
        sys.exit(1)

    if not hasattr(module, "ask"):
        print(json.dumps({
            "status": "error",
            "error": "Fungsi 'ask' tidak ditemukan pada modul reasoning.",
        }))
        sys.exit(1)

    # Flush stderr sebelum inferensi (agar log muncul sebelum crash potensial)
    sys.stderr.flush()

    try:
        import inspect
        ask_sig = inspect.signature(module.ask)
        ask_kwargs = {
            "query": query,
            "top_k": top_k,
            "use_vector_store": use_vector_store,
        }
        if "limit" in ask_sig.parameters:
            ask_kwargs["limit"] = limit
        if "disable_splade" in ask_sig.parameters:
            ask_kwargs["disable_splade"] = flags["disable_splade"]
        if "decomp_mode" in ask_sig.parameters:
            ask_kwargs["decomp_mode"] = flags["decomp_mode"]

        result = module.ask(**ask_kwargs)
        # Tulis hasil ke stdout sebagai JSON
        print(json.dumps({"status": "ok", "mode": mode, "result": result}, ensure_ascii=False))
        sys.stdout.flush()
    except Exception as e:
        print(json.dumps({
            "status": "error",
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
        }))
        sys.exit(1)


if __name__ == "__main__":
    main()
