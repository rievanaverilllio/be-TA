# -*- coding: utf-8 -*-
"""
api_server.py

File perantara (bridge connector) untuk mengekspos pipeline Text2SQL
(01-query_under_standing - cot resoning.py) ke Frontend Next.js (FE-text2sql)
melalui REST API berbasis FastAPI + Uvicorn.

Arsitektur: Job Queue + Polling
- POST /api/query  -> Langsung return job_id (non-blocking)
- GET  /api/jobs/{job_id} -> Polling status & hasil (done/running/error)
"""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import uuid
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Inisialisasi FastAPI app
app = FastAPI(
    title="Text2SQL CoT Reasoning & Inference API",
    description="Bridge API Service menghubungkan Next.js Frontend ke Backend Python Text2SQL CoT Reasoning",
    version="3.0.0-subprocess",
)

# Aktifkan CORS untuk komunikasi dengan Next.js (port 3000 atau port lain)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Untuk lingkungan lokal/dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path ke file modul reasoning
BASE_DIR = Path(__file__).resolve().parent
REASONING_MODULE_PATH = (
    BASE_DIR
    / "resoning_and_inference"
    / "01-query_under_standing - query decomp.py"
)
if not REASONING_MODULE_PATH.exists():
    REASONING_MODULE_PATH = (
        BASE_DIR
        / "resoning_and_inference"
        / "01-query_under_standing - cot resoning.py"
    )

# Global reference untuk caching modul setelah dimuat
_reasoning_module = None

# =====================================================
# JOB QUEUE: Thread-safe in-memory store untuk jobs
# =====================================================
_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()

# Batas waktu maksimum untuk satu inferensi (35 menit).
# Jika thread inference mati (crash C-level), watchdog akan menandai job sebagai error.
MAX_INFERENCE_SECONDS = 35 * 60  # 35 menit


def _get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _jobs_lock:
        return _jobs.get(job_id)


def _set_job(job_id: str, data: Dict[str, Any]):
    with _jobs_lock:
        _jobs[job_id] = data


def _update_job(job_id: str, updates: Dict[str, Any]):
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(updates)


def _cleanup_old_jobs():
    """Hapus jobs yang sudah selesai lebih dari 30 menit yang lalu."""
    with _jobs_lock:
        now = datetime.now(timezone.utc)
        to_delete = []
        for jid, job in _jobs.items():
            if job.get("status") in ("done", "error"):
                finished_at = job.get("finished_at")
                if finished_at:
                    elapsed = (now - finished_at).total_seconds()
                    if elapsed > 1800:  # 30 menit
                        to_delete.append(jid)
        for jid in to_delete:
            del _jobs[jid]


def _watchdog_loop():
    """
    Watchdog thread yang berjalan setiap menit.
    Menandai job yang stuck di status 'running' lebih dari MAX_INFERENCE_SECONDS
    sebagai 'error'. Ini menangani kasus crash C-level (GGML_ASSERT dari llama.cpp)
    di mana Python exception handler tidak sempat dipanggil.
    """
    import time
    print("[Watchdog] Thread dimulai. Memantau jobs setiap 60 detik.")
    while True:
        time.sleep(60)
        now = datetime.now(timezone.utc)
        stuck_jobs = []
        with _jobs_lock:
            for jid, job in _jobs.items():
                if job.get("status") == "running":
                    started_at = job.get("started_at")
                    if started_at:
                        elapsed = (now - started_at).total_seconds()
                        if elapsed > MAX_INFERENCE_SECONDS:
                            stuck_jobs.append((jid, elapsed))
        for jid, elapsed in stuck_jobs:
            print(
                f"[Watchdog] Job {jid} stuck di 'running' selama {elapsed:.0f}s "
                f"(> {MAX_INFERENCE_SECONDS}s). Menandai sebagai 'error'."
            )
            _update_job(jid, {
                "status": "error",
                "finished_at": now,
                "error": (
                    f"Inferensi melebihi batas waktu {MAX_INFERENCE_SECONDS // 60} menit. "
                    "Kemungkinan terjadi crash internal pada llama.cpp (GGML_ASSERT). "
                    "Periksa log terminal backend dan restart server jika perlu."
                ),
            })
        _cleanup_old_jobs()


def get_reasoning_module():
    """
    Memuat modul '01-query_under_standing - cot resoning.py' secara dinamis
    tanpa masalah pada spasi atau karakter nomor pada nama file.
    """
    global _reasoning_module
    if _reasoning_module is not None:
        return _reasoning_module

    if not REASONING_MODULE_PATH.exists():
        raise FileNotFoundError(
            f"Modul Text2SQL tidak ditemukan di path: {REASONING_MODULE_PATH}"
        )

    module_name = "text2sql_cot_reasoning_module"
    spec = importlib.util.spec_from_file_location(
        module_name, str(REASONING_MODULE_PATH)
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Gagal membuat import spec untuk file: {REASONING_MODULE_PATH}"
        )

    module = importlib.util.module_from_spec(spec)
    if str(REASONING_MODULE_PATH.parent) not in sys.path:
        sys.path.insert(0, str(REASONING_MODULE_PATH.parent))

    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # Override hardcoded path secara dinamis
    try:
        if hasattr(module, "MODEL_PATH") and not getattr(
            module.MODEL_PATH, "exists", lambda: False
        )():
            local_model_path = (
                BASE_DIR / "gguf-van" / "merged-llama3-instruct-sql.Q8_0.gguf"
            )
            if local_model_path.exists():
                module.MODEL_PATH = local_model_path
                print(f"[*] Override MODEL_PATH -> {module.MODEL_PATH}")

        if hasattr(module, "DB_SQL_PATH") and not getattr(
            module.DB_SQL_PATH, "exists", lambda: False
        )():
            local_db_path = BASE_DIR / "db.sql"
            if local_db_path.exists():
                module.DB_SQL_PATH = local_db_path
                print(f"[*] Override DB_SQL_PATH -> {module.DB_SQL_PATH}")

        if hasattr(module, "TEXT_INDEXING_PATH") and not getattr(
            module.TEXT_INDEXING_PATH, "exists", lambda: False
        )():
            local_idx_path = (
                BASE_DIR / "pre-processing-model" / "04-text_indexing.py"
            )
            if local_idx_path.exists():
                module.TEXT_INDEXING_PATH = local_idx_path

        if hasattr(module, "SCHEMA_DESC_DIR") and not getattr(
            module.SCHEMA_DESC_DIR, "exists", lambda: False
        )():
            local_desc_dir = (
                BASE_DIR / "pre-processing-model" / "03-schema-description"
            )
            if local_desc_dir.exists():
                module.SCHEMA_DESC_DIR = local_desc_dir

        if hasattr(module, "VECTOR_STORE_DIR") and not getattr(
            module.VECTOR_STORE_DIR, "exists", lambda: False
        )():
            local_vec_dir = BASE_DIR / "vector_store 20260527"
            if local_vec_dir.exists():
                module.VECTOR_STORE_DIR = local_vec_dir
                print(f"[*] Override VECTOR_STORE_DIR -> {module.VECTOR_STORE_DIR}")
    except Exception as e:
        print(f"[!] Warning saat override path: {str(e)}")

    _reasoning_module = module
    return _reasoning_module


# =====================================================
# Pydantic Schemas
# =====================================================
class QueryRequest(BaseModel):
    query: Optional[str] = Field(
        None, description="Pertanyaan natural language pengguna"
    )
    messages: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Riwayat percakapan dari Vercel AI SDK atau antarmuka chat",
    )
    top_k: int = Field(10, description="Top-K kandidat SPLADE")
    limit: int = Field(5, description="Batas hasil vektor")
    use_vector_store: bool = Field(True, description="Gunakan vector store")

    def get_query_text(self) -> str:
        if self.query and self.query.strip():
            return self.query.strip()

        if self.messages and len(self.messages) > 0:
            last_msg = self.messages[-1]
            if isinstance(last_msg, dict):
                content = last_msg.get("content")
                if content and isinstance(content, str) and content.strip():
                    return content.strip()

                parts = last_msg.get("parts", [])
                if isinstance(parts, list):
                    texts = [
                        p.get("text", "")
                        for p in parts
                        if isinstance(p, dict)
                        and p.get("type") == "text"
                        and p.get("text")
                    ]
                    if texts:
                        return " ".join(texts).strip()

        return ""


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str  # "queued" | "running" | "done" | "error"
    query: Optional[str] = None
    submitted_at: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    # Hasil (hanya ada jika status == "done")
    sql: Optional[str] = None
    reasoning_trace: Optional[Dict[str, Any]] = None
    reasoning_trace_raw: Optional[str] = None
    columns: Optional[List[str]] = None
    allowed_tables: Optional[List[str]] = None
    schema_valid: Optional[bool] = None
    schema_violations: Optional[List[str]] = None
    data: Optional[List[Dict[str, Any]]] = None
    data_columns: Optional[List[str]] = None
    execution_error: Optional[str] = None
    # Error message (hanya ada jika status == "error")
    error: Optional[str] = None


class ExecuteSqlRequest(BaseModel):
    sql: str = Field(
        ..., description="Query SQL yang akan dieksekusi ulang ke database PostgreSQL"
    )


def execute_sql_on_postgres(
    sql: str,
) -> tuple[Optional[List[Dict[str, Any]]], Optional[List[str]], Optional[str]]:
    """
    Menjalankan query SQL langsung ke database PostgreSQL.
    """
    if not sql or not sql.strip():
        return None, None, "Query SQL kosong"

    import re
    no_comments = re.sub(r"/\*[\s\S]*?\*/", " ", sql)
    no_comments = re.sub(r"--.*$", " ", no_comments, flags=re.MULTILINE).strip()
    cleaned_check = re.sub(r";+\s*$", "", no_comments).strip()
    if not cleaned_check:
        return None, None, "Query SQL kosong"
    if ";" in cleaned_check:
        return None, None, "Hanya satu pernyataan SELECT yang diizinkan."
    if not re.match(r"^select\b", cleaned_check, flags=re.IGNORECASE):
        return None, None, "Hanya pernyataan SELECT yang diizinkan."
    without_literals = re.sub(r"'(?:[^']|'')*'", "''", cleaned_check)
    forbidden_re = re.compile(
        r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy|call|execute|merge|vacuum|comment|pg_sleep|set|reset|lock|with|into|prepare|deallocate|discard|listen|notify|load|reindex|cluster|security|owner)\b",
        re.IGNORECASE,
    )
    if forbidden_re.search(without_literals):
        return (
            None,
            None,
            "SQL mengandung perintah yang diblokir (hanya SELECT read-only yang diizinkan).",
        )

    try:
        import psycopg2
        import psycopg2.extras
    except ImportError:
        return (
            None,
            None,
            "psycopg2 tidak terinstal. Jalankan: pip install psycopg2-binary",
        )

    host = os.environ.get("PG_HOST", "localhost")
    port = int(os.environ.get("PG_PORT", 5432))
    user = os.environ.get("PG_USER", "postgres")
    password = os.environ.get("PG_PASSWORD", "4umarbinabdulaziz")
    database = os.environ.get("PG_DATABASE", "llm_text_to_sql")
    schema = os.environ.get("PG_SCHEMA", "public")

    try:
        conn = psycopg2.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            dbname=database,
        )
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(
            cursor_factory=psycopg2.extras.RealDictCursor
        ) as cursor_ctx:
            if schema:
                try:
                    cursor_ctx.execute(f"SET search_path = {schema}, public;")
                except Exception:
                    pass

            clean_sql = sql.strip()
            if clean_sql.endswith(";"):
                clean_sql = clean_sql[:-1]
            clean_sql = clean_sql.replace("`", "").replace("\\'", "''")

            cursor_ctx.execute(clean_sql)
            if cursor_ctx.description:
                col_names = [col.name for col in cursor_ctx.description]
                rows = cursor_ctx.fetchall()

                def _safe_val(v):
                    if v is None or isinstance(v, (int, float, str, bool)):
                        return v
                    return str(v)

                data = [
                    {k: _safe_val(v) for k, v in dict(row).items()}
                    for row in rows
                ]
                conn.close()
                return data, col_names, None
            else:
                conn.close()
                return (
                    [{"status": "Query berhasil dieksekusi (0 baris data)"}],
                    ["status"],
                    None,
                )
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, None, str(e)


def _run_inference_job(
    job_id: str,
    query_text: str,
    top_k: int,
    limit: int,
    use_vector_store: bool,
):
    """
    Menjalankan satu job inferensi Text2SQL dalam SUBPROCESS TERPISAH (inference_worker.py).

    Keunggulan vs thread:
    - Jika llama.cpp mengalami crash C-level (GGML_ASSERT / abort()),
      hanya subprocess child yang mati. API server induk tetap hidup.
    - api_server.py mendeteksi crash via exit code != 0 dan langsung
      menandai job sebagai 'error' dengan pesan yang jelas.
    - Setiap job mendapat konteks model yang bersih (tanpa state sisa).
    """
    _update_job(job_id, {
        "status": "running",
        "started_at": datetime.now(timezone.utc),
    })
    print(f"[JOB {job_id}] Launching subprocess for: {query_text!r}")

    worker_script = BASE_DIR / "inference_worker.py"
    if not worker_script.exists():
        _update_job(job_id, {
            "status": "error",
            "finished_at": datetime.now(timezone.utc),
            "error": f"inference_worker.py tidak ditemukan di {worker_script}. Pastikan file ada.",
        })
        return

    input_payload = json.dumps({
        "query": query_text,
        "top_k": top_k,
        "limit": limit,
        "use_vector_store": use_vector_store,
    }, ensure_ascii=False)

    proc = None
    try:
        proc = subprocess.Popen(
            [sys.executable, str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        # communicate() menunggu subprocess selesai ATAU timeout.
        # Jika subprocess crash (GGML_ASSERT), communicate() kembali segera
        # dengan returncode != 0 — tidak perlu watchdog lagi.
        stdout, stderr = proc.communicate(
            input=input_payload,
            timeout=MAX_INFERENCE_SECONDS,
        )

        # Log stderr subprocess (warnings, progress, dll.)
        if stderr.strip():
            # Tampilkan hanya 2000 karakter terakhir untuk menghindari log spam
            print(f"[JOB {job_id}] Worker stderr:\n{stderr.strip()[-2000:]}")

        if proc.returncode != 0:
            # Subprocess crash atau exit dengan error
            err_snippet = stderr.strip()[-800:] if stderr.strip() else "(tidak ada output stderr)"
            raise RuntimeError(
                f"Subprocess crash (exit code {proc.returncode}). "
                f"Kemungkinan GGML_ASSERT dari llama.cpp. "
                f"Stderr terakhir:\n{err_snippet}"
            )

        # Parse hasil JSON dari stdout
        try:
            output = json.loads(stdout.strip())
        except json.JSONDecodeError as je:
            raise RuntimeError(
                f"Output subprocess bukan JSON valid: {je}. "
                f"Stdout snippet: {stdout.strip()[:300]}"
            )

        if output.get("status") == "error":
            raise RuntimeError(
                output.get("error", "Inferensi gagal di subprocess worker.")
            )

        res = output.get("result", {})
        if not res:
            raise RuntimeError("Subprocess mengembalikan result kosong.")

        # Eksekusi SQL hasil inferensi ke PostgreSQL
        sql_query = res.get("sql", "")
        data_rows, data_cols, exec_err = execute_sql_on_postgres(sql_query)

        finished = datetime.now(timezone.utc)
        job = _get_job(job_id)
        started = job.get("started_at") if job else None
        elapsed = (finished - started).total_seconds() if started else None

        _update_job(job_id, {
            "status": "done",
            "finished_at": finished,
            "elapsed_seconds": elapsed,
            "sql": sql_query,
            "reasoning_trace": res.get("reasoning_trace"),
            "reasoning_trace_raw": res.get("reasoning_trace_raw", ""),
            "columns": res.get("columns", []),
            "allowed_tables": res.get("allowed_tables", []),
            "schema_valid": bool(res.get("schema_valid", False)),
            "schema_violations": res.get("schema_violations", []),
            "data": data_rows,
            "data_columns": data_cols,
            "execution_error": exec_err,
        })
        print(f"[JOB {job_id}] Done in {elapsed:.1f}s. SQL: {sql_query[:80]}")

    except subprocess.TimeoutExpired:
        # Subprocess melebihi batas waktu — paksa hentikan
        if proc:
            try:
                proc.kill()
                proc.communicate(timeout=5)
            except Exception:
                pass
        err_msg = (
            f"Inferensi melebihi batas waktu {MAX_INFERENCE_SECONDS // 60} menit. "
            "Subprocess worker dihentikan paksa."
        )
        print(f"[JOB {job_id}] TIMEOUT: {err_msg}")
        _update_job(job_id, {
            "status": "error",
            "finished_at": datetime.now(timezone.utc),
            "error": err_msg,
        })

    except Exception as e:
        import traceback as _tb
        tb_str = _tb.format_exc()
        print(f"[JOB {job_id}] ERROR: {e}\n{tb_str}")
        _update_job(job_id, {
            "status": "error",
            "finished_at": datetime.now(timezone.utc),
            "error": f"{type(e).__name__}: {str(e)}",
        })

    # Bersihkan jobs lama sesekali
    _cleanup_old_jobs()


# =====================================================
# Endpoints
# =====================================================

@app.get("/", tags=["Root"])
async def root():
    return {
        "service": "Text2SQL CoT Reasoning Bridge API",
        "version": "2.0.0-jobqueue",
        "architecture": "Job Queue + Polling",
        "docs_url": "/docs",
        "endpoints": [
            "POST /api/query -> Submit job (non-blocking)",
            "GET  /api/jobs/{job_id} -> Poll job status",
            "/health",
            "/diagnostic",
        ],
    }


@app.get("/health", tags=["Monitoring"])
async def health_check():
    """Memeriksa kesehatan server serta kesiapan modul text2sql."""
    module_loaded = _reasoning_module is not None
    with _jobs_lock:
        total_jobs = len(_jobs)
        running_jobs = sum(1 for j in _jobs.values() if j.get("status") == "running")
    return {
        "status": "ok",
        "server_version": "2.0.0-jobqueue",
        "module_loaded": module_loaded,
        "jobs_total": total_jobs,
        "jobs_running": running_jobs,
        "module_path": str(REASONING_MODULE_PATH),
        "pg_host": os.environ.get("PG_HOST", "localhost"),
        "pg_database": os.environ.get("PG_DATABASE", "llm_text_to_sql"),
    }


@app.get("/diagnostic", tags=["Monitoring"])
async def diagnostic():
    """Endpoint diagnostic: memuat modul dan memeriksa semua aset tanpa menjalankan inference."""
    result = {}
    try:
        mod = get_reasoning_module()
        result["module_load"] = "OK"
        result["has_ask"] = hasattr(mod, "ask")
        result["model_path"] = str(getattr(mod, "MODEL_PATH", "N/A"))
        result["vector_store_dir"] = str(getattr(mod, "VECTOR_STORE_DIR", "N/A"))
        result["schema_desc_dir"] = str(getattr(mod, "SCHEMA_DESC_DIR", "N/A"))
    except Exception as e:
        import traceback
        result["module_load"] = "ERROR"
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()

    # Tes koneksi PostgreSQL
    try:
        data, cols, err = execute_sql_on_postgres("SELECT 1 AS ping")
        result["postgres"] = "OK" if not err else f"ERROR: {err}"
    except Exception as e:
        result["postgres"] = f"EXCEPTION: {e}"

    return result


@app.on_event("startup")
async def on_startup():
    """Pre-load module dan SPLADE saat server start agar terhindar dari timeout pada request pertama."""
    try:
        mod = get_reasoning_module()
        print(f"[*] Startup: Modul inferensi berhasil dimuat. has_ask={hasattr(mod, 'ask')}")
        if hasattr(mod, "_load_splade_module"):
            print("[*] Startup: Memuat modul SPLADE dan dependensi PyTorch/Transformers...")
            splade_mod = mod._load_splade_module()
            print(f"[*] Startup: Modul SPLADE siap. has_load_schema_items={hasattr(splade_mod, 'load_schema_items')}")
    except Exception as e:
        import traceback
        print(f"[!] STARTUP ERROR: Gagal memuat modul inferensi atau SPLADE: {e}")
        traceback.print_exc()

    # Mulai watchdog thread untuk mendeteksi job yang crash/stuck
    watchdog_thread = threading.Thread(
        target=_watchdog_loop,
        daemon=True,
        name="job-watchdog",
    )
    watchdog_thread.start()
    print(f"[*] Startup: Watchdog aktif (timeout job: {MAX_INFERENCE_SECONDS // 60} menit).")



# =====================================================
# Job Queue Endpoints (Arsitektur Baru)
# =====================================================

@app.post("/api/query", response_model=JobSubmitResponse, tags=["Jobs"])
@app.post("/api/v1/query", response_model=JobSubmitResponse, tags=["Jobs"])
@app.post("/api/chat", response_model=JobSubmitResponse, tags=["Jobs"])
async def submit_query_job(request: QueryRequest):
    """
    Menerima pertanyaan NL dari frontend, mendaftarkan ke antrian job, dan
    LANGSUNG mengembalikan job_id tanpa menunggu inferensi selesai.
    Frontend harus polling GET /api/jobs/{job_id} untuk mengecek status dan hasil.
    """
    query_text = request.get_query_text()
    if not query_text:
        raise HTTPException(
            status_code=400,
            detail="Query tidak boleh kosong. Sertakan 'query' atau pesan pada 'messages'.",
        )

    # Pastikan modul sudah termuat (tanpa blocking — sudah di-load saat startup)
    try:
        mod = get_reasoning_module()
        if not hasattr(mod, "ask"):
            raise HTTPException(
                status_code=500,
                detail="Fungsi 'ask' tidak ditemukan pada modul inferensi.",
            )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Buat job baru
    job_id = str(uuid.uuid4())
    submitted_at = datetime.now(timezone.utc)
    _set_job(job_id, {
        "status": "queued",
        "query": query_text,
        "submitted_at": submitted_at,
        "started_at": None,
        "finished_at": None,
        "elapsed_seconds": None,
        "sql": None,
        "reasoning_trace": None,
        "reasoning_trace_raw": None,
        "columns": [],
        "allowed_tables": [],
        "schema_valid": False,
        "schema_violations": [],
        "data": None,
        "data_columns": None,
        "execution_error": None,
        "error": None,
    })

    # Jalankan inferensi di daemon thread (non-blocking)
    t = threading.Thread(
        target=_run_inference_job,
        args=(job_id, query_text, request.top_k, request.limit, request.use_vector_store),
        daemon=True,
        name=f"job-{job_id[:8]}",
    )
    t.start()

    print(f"[JOB {job_id}] Submitted: {query_text!r}")

    return JobSubmitResponse(
        job_id=job_id,
        status="queued",
        message=f"Job diterima dan sedang diproses. Poll GET /api/jobs/{job_id} untuk hasil.",
    )


@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse, tags=["Jobs"])
async def get_job_status(job_id: str):
    """
    Mengecek status dan hasil dari sebuah job inferensi Text2SQL.
    Status: queued -> running -> done | error
    """
    job = _get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Job '{job_id}' tidak ditemukan. Mungkin sudah kedaluwarsa atau ID salah.",
        )

    submitted = job.get("submitted_at")
    started = job.get("started_at")
    finished = job.get("finished_at")
    elapsed = job.get("elapsed_seconds")

    # Hitung elapsed_seconds secara realtime saat job masih running
    # (elapsed_seconds hanya tersimpan permanen setelah job selesai)
    status = job["status"]
    if status == "running" and started and elapsed is None:
        elapsed = (datetime.now(timezone.utc) - started).total_seconds()

    return JobStatusResponse(
        job_id=job_id,
        status=status,
        query=job.get("query"),
        submitted_at=submitted.isoformat() if submitted else None,
        started_at=started.isoformat() if started else None,
        finished_at=finished.isoformat() if finished else None,
        elapsed_seconds=elapsed,

        sql=job.get("sql"),
        reasoning_trace=job.get("reasoning_trace"),
        reasoning_trace_raw=job.get("reasoning_trace_raw"),
        columns=job.get("columns"),
        allowed_tables=job.get("allowed_tables"),
        schema_valid=job.get("schema_valid"),
        schema_violations=job.get("schema_violations"),
        data=job.get("data"),
        data_columns=job.get("data_columns"),
        execution_error=job.get("execution_error"),
        error=job.get("error"),
    )


@app.get("/api/jobs", tags=["Jobs"])
async def list_jobs():
    """Menampilkan daftar semua jobs aktif (untuk monitoring/debugging)."""
    with _jobs_lock:
        return {
            "total": len(_jobs),
            "jobs": [
                {
                    "job_id": jid,
                    "status": j.get("status"),
                    "query": j.get("query", "")[:80],
                    "submitted_at": j.get("submitted_at", "").isoformat() if j.get("submitted_at") else None,
                }
                for jid, j in _jobs.items()
            ],
        }


@app.post("/api/execute_sql", tags=["SQL"])
@app.post("/api/v1/execute_sql", tags=["SQL"])
async def execute_sql_endpoint(request: ExecuteSqlRequest):
    """
    Mengeksekusi ulang query SQL ke PostgreSQL dan mengembalikan SELURUH baris data tanpa pembatasan,
    khusus untuk keperluan tombol unduh full data di antarmuka frontend.
    """
    data_rows, data_cols, exec_err = execute_sql_on_postgres(request.sql)
    if exec_err:
        raise HTTPException(status_code=400, detail=exec_err)
    return {
        "status": "ok",
        "sql": request.sql,
        "rows": data_rows or [],
        "columns": data_cols or [],
        "total_rows": len(data_rows) if data_rows else 0,
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"[*] Memulai Text2SQL API Server (Job Queue) di http://localhost:{port} ...")
    uvicorn.run(app, host="0.0.0.0", port=port)
