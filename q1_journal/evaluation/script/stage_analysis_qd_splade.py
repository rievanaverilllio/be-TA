# -*- coding: utf-8 -*-
"""
stage_analysis_qd_splade.py
---------------------------
Analisis kinerja LENGKAP per-tahap untuk dua metode:
  * SPLADE (schema retrieval)
  * Query Decomposition / QD (reasoning steps)

Tidak memerlukan inferensi ulang: seluruh data diturunkan dari JSONL hasil
q1_evaluator.py (q1_results/{mode}/test_growntruth_type_{mode}.jsonl), yang
menyimpan `sql_prompt` (skema kandidat final), `steps`, `n_steps`,
`decomp_parse_ok`, `prompt_tokens`, latensi tiap tahap, dan `execution_match`.

Catatan metrik:
  Metrik `splade_recall` bawaan q1_evaluator hanya menghitung kolom *qualified*
  (tabel.kolom) di Gold SQL, sehingga query satu-tabel tanpa prefix (mis. seluruh
  kategori Easy) otomatis bernilai 1.0. Di sini kolom Gold di-resolve terhadap
  skema db.sql (termasuk kolom unqualified) sehingga recall lebih akurat.

Output (di results/):
  stage_analysis_qd_splade.txt   - laporan
  stage_analysis_qd_splade.json  - ringkasan
  stage_analysis_detail.csv      - detail per test per mode

Usage:
  python stage_analysis_qd_splade.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR   = Path(__file__).resolve().parent
BASE_DIR     = SCRIPT_DIR.parent if SCRIPT_DIR.name == "script" else SCRIPT_DIR
PROJECT_ROOT = BASE_DIR.parent.parent
INFER_DIR    = PROJECT_ROOT / "q1_journal" / "inference" / "q1_results"
OUT_DIR      = BASE_DIR / "results"

MODES        = ["qd_splade", "only_qd", "only_splade", "baseline"]
DIFFICULTIES = ["Easy", "Medium", "Hard", "Extra (Nested Query)"]

SPLADE_MODES = ["qd_splade", "only_splade"]
QD_MODES     = ["qd_splade", "only_qd"]
# (mode dengan QD, kontrol tanpa QD, label)
QD_PAIRS = [
    ("qd_splade", "only_splade", "QD + SPLADE vs SPLADE Only (efek QD, dengan SPLADE)"),
    ("only_qd",   "baseline",    "QD Only vs Baseline (efek QD, tanpa SPLADE)"),
]
# (mode dengan SPLADE, kontrol tanpa SPLADE, label)
SPLADE_PAIRS = [
    ("qd_splade",   "only_qd",  "QD + SPLADE vs QD Only (efek SPLADE, dengan QD)"),
    ("only_splade", "baseline", "SPLADE Only vs Baseline (efek SPLADE, tanpa QD)"),
]


# =============================================================================
# Loading helpers
# =============================================================================

def _load_evalmod():
    """Import evaluasi_q1_final untuk memakai parser SQL & skema yang sama."""
    spec = importlib.util.spec_from_file_location(
        "evaluasi_q1_final", SCRIPT_DIR / "evaluasi_q1_final.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["evaluasi_q1_final"] = mod  # dibutuhkan oleh @dataclass
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


_EV = None


def _ev():
    global _EV
    if _EV is None:
        _EV = _load_evalmod()
    return _EV


def load_jsonl(mode: str) -> Dict[int, Dict[str, Any]]:
    path = INFER_DIR / mode / f"test_growntruth_type_{mode}.jsonl"
    out: Dict[int, Dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[int(r.get("test_id", 0))] = r
    return out


# =============================================================================
# Gold / prompt parsing
# =============================================================================

def _tobool(v: Any) -> Optional[bool]:
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in ("true", "1")


def parse_prompt_schema(sql_prompt: str) -> Dict[str, Set[str]]:
    """Ambil {tabel: {kolom}} dari blok skema di awal sql_prompt."""
    head = sql_prompt.split("### Question:")[0]
    schema: Dict[str, Set[str]] = {}
    for line in head.splitlines():
        line = line.strip()
        if not line or line.startswith("--") or ":" not in line:
            continue
        t, cols = line.split(":", 1)
        schema[t.strip().lower()] = {c.strip().lower() for c in cols.split(",") if c.strip()}
    return schema


def gold_tables_columns(gold_sql: str) -> Tuple[Set[str], Set[str]]:
    """Resolve tabel & kolom (table.col) Gold SQL terhadap db.sql menggunakan SQLGlot AST."""
    from sqlglot import exp

    ev = _ev()
    db = ev._load_db_schema()
    ast = ev._parse_sql_ast(gold_sql or "")
    if ast is None:
        return set(), set()

    tables = {t.name.lower() for t in ast.find_all(exp.Table) if t.name and t.name.lower() in db}
    amap = {
        t.alias.lower(): t.name.lower()
        for t in ast.find_all(exp.Table)
        if t.name and t.alias and t.alias.lower() != t.name.lower()
    }
    col_aliases = {a.alias.lower() for a in ast.find_all(exp.Alias) if a.alias}
    cols: Set[str] = set()
    for c in ast.find_all(exp.Column):
        cn = (c.name or "").lower()
        tn = (c.table or "").lower()
        if not cn or cn == "*":
            continue
        if tn:
            rt = amap.get(tn, tn)
            if rt in db and cn in db[rt]:
                cols.add(f"{rt}.{cn}")
        else:
            if cn in col_aliases:
                continue
            for t in tables:
                if cn in db[t]:
                    cols.add(f"{t}.{cn}")
    return tables, cols


def _norm_words(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _steps_list(rec: Dict[str, Any]) -> List[str]:
    raw = rec.get("steps")
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if not raw:
        return []
    try:
        import ast
        v = ast.literal_eval(str(raw))
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else []
    except Exception:
        return []


def _mention_table(name: str, text: str) -> bool:
    """Tabel dianggap disebut jika salah satu kata bermakna nama tabel muncul
    (kata generik seperti 'data'/'and' diabaikan), mis. employee_data -> 'employee'."""
    generic = {"data", "and", "the", "info"}
    toks = [t for t in _norm_words(name).split() if t not in generic and len(t) > 2]
    return any(_mention(t, text) for t in toks)


def _mention(name: str, text: str) -> bool:
    """Apakah identifier (snake_case) disebut di teks langkah (spasi/underscore)."""
    n = _norm_words(name)
    if not n:
        return False
    if n in text:
        return True
    # singular/plural sederhana
    return n.rstrip("s") in text if len(n) > 3 else False


# =============================================================================
# Per-record metrics
# =============================================================================

def analyze_record(rec: Dict[str, Any], mode: str) -> Dict[str, Any]:
    gold_t, gold_c = gold_tables_columns(rec.get("gold_sql", ""))
    prompt_schema = parse_prompt_schema(rec.get("sql_prompt", "") or "")
    cand_c = {f"{t}.{c}" for t, cs in prompt_schema.items() for c in cs}
    cand_t = set(prompt_schema)

    d: Dict[str, Any] = {
        "test_id": int(rec.get("test_id", 0)),
        "mode": mode,
        "difficulty": rec.get("difficulty_type", "Unknown"),
        "ex": _tobool(rec.get("execution_match")),
        "error": bool(rec.get("error")),
        "total_latency_s": rec.get("total_latency_s"),
        "splade_latency_s": rec.get("splade_latency_s"),
        "reasoning_latency_s": rec.get("reasoning_latency_s"),
        "prompt_tokens": int(rec.get("prompt_tokens", 0) or 0),
        "prompt_chars": len(rec.get("sql_prompt", "") or ""),
        "n_gold_tables": len(gold_t),
        "n_gold_cols": len(gold_c),
        "n_cand_tables": len(cand_t),
        "n_cand_cols": len(cand_c),
    }

    # ---- SPLADE retrieval quality (kolom/tabel di skema prompt) -----------
    hit_c = gold_c & cand_c
    hit_t = gold_t & cand_t
    d["col_recall"]   = (len(hit_c) / len(gold_c)) if gold_c else None
    d["table_recall"] = (len(hit_t) / len(gold_t)) if gold_t else None
    d["col_precision"] = (len(hit_c) / len(cand_c)) if cand_c else None
    d["col_full_hit"]   = (len(hit_c) == len(gold_c)) if gold_c else None
    d["table_full_hit"] = (len(hit_t) == len(gold_t)) if gold_t else None
    d["missed_cols"]    = "|".join(sorted(gold_c - cand_c))
    d["legacy_splade_recall"] = rec.get("splade_recall")

    # ---- QD reasoning quality ----------------------------------------------
    steps = _steps_list(rec)
    text = _norm_words(" ".join(steps))
    d["decomp_parse_ok"] = _tobool(rec.get("decomp_parse_ok"))
    d["n_steps"] = int(rec.get("n_steps", 0) or len(steps) or 0)
    d["steps_words"] = len(text.split()) if text else 0
    if steps:
        d["gold_table_mention"] = (
            sum(_mention_table(t, text) for t in gold_t) / len(gold_t) if gold_t else None
        )
        gcols = {c.split(".", 1)[1] for c in gold_c}
        d["gold_col_mention"] = (
            sum(_mention(c, text) for c in gcols) / len(gcols) if gcols else None
        )
    else:
        d["gold_table_mention"] = None
        d["gold_col_mention"] = None
    return d


def build_rows() -> Dict[str, List[Dict[str, Any]]]:
    rows: Dict[str, List[Dict[str, Any]]] = {}
    for m in MODES:
        recs = load_jsonl(m)
        rows[m] = [analyze_record(recs[k], m) for k in sorted(recs)]
    return rows


# =============================================================================
# Aggregation helpers
# =============================================================================

def _vals(rs: List[Dict], key: str) -> List[float]:
    return [r[key] for r in rs if r.get(key) is not None]


def _mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _median(xs: List[float]) -> Optional[float]:
    return st.median(xs) if xs else None


def _rate(xs: List[Any]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(1 for x in xs if x) / len(xs) if xs else None


def _fmt(v: Optional[float], kind: str = "f4") -> str:
    if v is None:
        return "N/A"
    if kind == "pct":
        return f"{v * 100:.2f}%"
    if kind == "s":
        return f"{v:.2f} s"
    if kind == "f2":
        return f"{v:.2f}"
    return f"{v:.4f}"


def _subset(rs: List[Dict], diff: Optional[str]) -> List[Dict]:
    return rs if diff is None else [r for r in rs if r["difficulty"] == diff]


def _levels() -> List[Optional[str]]:
    return DIFFICULTIES + [None]


def _lbl(diff: Optional[str]) -> str:
    return "ALL" if diff is None else diff


def _mcnemar(a: Dict[int, bool], b: Dict[int, bool]) -> Tuple[int, int, int, int, float]:
    """a = kontrol, b = metode. n01 = b benar & a salah (perbaikan)."""
    ids = sorted(set(a) & set(b))
    n11 = sum(1 for i in ids if a[i] and b[i])
    n10 = sum(1 for i in ids if a[i] and not b[i])
    n01 = sum(1 for i in ids if not a[i] and b[i])
    n00 = sum(1 for i in ids if not a[i] and not b[i])
    nd = n10 + n01
    if nd == 0:
        return n11, n10, n01, n00, 1.0
    k = min(n10, n01)
    p = min(1.0, 2.0 * sum(math.comb(nd, i) for i in range(k + 1)) / (2.0 ** nd))
    return n11, n10, n01, n00, p


def _ex_map(rs: List[Dict], diff: Optional[str] = None) -> Dict[int, bool]:
    return {r["test_id"]: bool(r["ex"]) for r in _subset(rs, diff)}


def _ranks(xs: List[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3 or len(x) != len(y):
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


# =============================================================================
# Report: SPLADE
# =============================================================================

def _table(header: List[str], rows: List[List[str]], widths: List[int]) -> List[str]:
    out = ["  " + "".join(h.ljust(w) for h, w in zip(header, widths))]
    out.append("  " + "-" * sum(widths))
    for r in rows:
        out.append("  " + "".join(str(c).ljust(w) for c, w in zip(r, widths)))
    return out


def report_splade(rows: Dict[str, List[Dict]]) -> Tuple[str, Dict[str, Any]]:
    L: List[str] = []
    js: Dict[str, Any] = {}
    L.append(
        "\n  Mengevaluasi SPLADE sebagai tahap schema retrieval (top-k kolom kandidat).\n"
        "  Gold kolom/tabel di-resolve terhadap db.sql (termasuk kolom unqualified), sehingga\n"
        "  berbeda dari `splade_recall` bawaan yang bernilai 1.0 untuk Gold tanpa prefix tabel.\n"
        "  Kolom kandidat diturunkan dari blok skema pada sql_prompt yang benar-benar dilihat LLM.\n"
        "  Query dengan Gold tanpa kolom/tabel terresolve (mis. COUNT(*)) dikeluarkan dari recall.\n"
    )

    # ---- A. Retrieval quality per mode x difficulty -----------------------
    for mode in SPLADE_MODES:
        rs = rows.get(mode, [])
        L.append("  " + "-" * 70)
        L.append(f"  Mode: {mode.upper()}")
        L.append("  " + "-" * 70)
        if not rs:
            L.append("  [DATA TIDAK TERSEDIA]")
            continue
        hdr = ["Difficulty", "n", "ColRecall", "TblRecall", "ColPrec", "ColFullHit",
               "TblFullHit", "AvgCand", "LegacyRec"]
        w = [24, 5, 11, 11, 10, 12, 12, 9, 10]
        body = []
        js.setdefault(mode, {})["splade"] = {}
        for diff in _levels():
            sub = _subset(rs, diff)
            cr = _mean(_vals(sub, "col_recall"))
            tr = _mean(_vals(sub, "table_recall"))
            cp = _mean(_vals(sub, "col_precision"))
            fh = _rate([r["col_full_hit"] for r in sub])
            tf = _rate([r["table_full_hit"] for r in sub])
            ac = _mean([r["n_cand_cols"] for r in sub])
            lg = _mean([float(x) for x in (r.get("legacy_splade_recall") for r in sub) if x not in (None, "")])
            body.append([_lbl(diff), len(sub), _fmt(cr), _fmt(tr), _fmt(cp),
                         _fmt(fh, "pct"), _fmt(tf, "pct"), _fmt(ac, "f2"), _fmt(lg)])
            js[mode]["splade"][_lbl(diff)] = {
                "n": len(sub), "col_recall": cr, "table_recall": tr,
                "col_precision": cp, "col_full_hit_rate": fh,
                "table_full_hit_rate": tf, "avg_candidate_cols": ac, "legacy_recall": lg,
            }
        L += _table(hdr, body, w)
        L.append(
            "\n  CARA MEMBACA TABEL (per kolom):\n"
            "    n          : jumlah pertanyaan pada kategori tersebut.\n"
            "    ColRecall  : rata-rata (kolom Gold yang ada di skema prompt / seluruh kolom Gold). 1.0 = semua\n"
            "                 kolom yang dibutuhkan terambil SPLADE. Makin tinggi makin baik.\n"
            "    TblRecall  : sama seperti ColRecall tetapi untuk tabel.\n"
            "    ColPrec    : rata-rata (kolom kandidat yang dipakai Gold / seluruh kolom kandidat). Rendah wajar\n"
            "                 karena SPLADE sengaja mengambil top-10 kolom (banyak yang tidak dipakai).\n"
            "    ColFullHit : % pertanyaan di mana SEMUA kolom Gold terambil (ukuran paling ketat).\n"
            "    TblFullHit : % pertanyaan di mana SEMUA tabel Gold terambil.\n"
            "    AvgCand    : rata-rata jumlah kolom kandidat di prompt (k=10).\n"
            "    LegacyRec  : metrik `splade_recall` lama dari q1_evaluator (hanya kolom ber-prefix tabel;\n"
            "                 Gold tanpa prefix dianggap 1.0, jadi cenderung terlalu optimis).\n"
            "    Contoh: ColRecall 0.65 & ColFullHit 33% = rata-rata 65% kolom Gold terambil, tetapi hanya 1 dari 3\n"
            "    pertanyaan yang kolomnya lengkap.\n"
        )

        # ---- Dampak retrieval terhadap EX ----
        L.append("  Dampak kelengkapan retrieval terhadap Execution Accuracy (EX):")
        L.append("  (EX Rate = % query yang hasil eksekusi SQL prediksi sama dengan SQL Gold. Membandingkan EX saat\n"
                 "   retrieval lengkap vs tidak lengkap; jika selisihnya besar, retrieval adalah bottleneck.)")
        hdr2 = ["Kondisi", "n", "EX Rate"]
        w2 = [44, 6, 10]
        full = [r for r in rs if r["col_full_hit"] is True]
        part = [r for r in rs if r["col_full_hit"] is False]
        b2 = [
            ["Seluruh kolom Gold terambil", len(full), _fmt(_rate([r["ex"] for r in full]), "pct")],
            ["Ada kolom Gold yang terlewat", len(part), _fmt(_rate([r["ex"] for r in part]), "pct")],
        ]
        L += _table(hdr2, b2, w2)
        L.append("  (Dibaca: jika EX saat retrieval lengkap jauh lebih tinggi, retrieval SPLADE adalah bottleneck.)")
        js[mode]["ex_by_retrieval"] = {
            "full_hit": {"n": len(full), "ex": _rate([r["ex"] for r in full])},
            "miss": {"n": len(part), "ex": _rate([r["ex"] for r in part])},
        }
        # kolom Gold yang paling sering terlewat
        miss_cnt: Dict[str, int] = {}
        for r in rs:
            for c in filter(None, r["missed_cols"].split("|")):
                miss_cnt[c] = miss_cnt.get(c, 0) + 1
        top = sorted(miss_cnt.items(), key=lambda kv: -kv[1])[:8]
        if top:
            L.append("\n  Kolom Gold yang paling sering terlewat (SPLADE miss):")
            for c, n in top:
                L.append(f"    - {c:<48} {n}x")
        L.append("")

    # ---- B. Efisiensi konteks vs baseline ---------------------------------
    L.append("  " + "-" * 70)
    L.append("  Efisiensi Konteks Skema (SPLADE vs Full Schema / Baseline)")
    L.append("  " + "-" * 70)
    hdr3 = ["Mode", "AvgCols", "AvgTables", "AvgPromptTok", "AvgPromptChars", "Reduksi Kolom"]
    w3 = [16, 10, 11, 14, 16, 14]
    base = rows.get("baseline", [])
    base_cols = _mean([r["n_cand_cols"] for r in base]) if base else None
    b3 = []
    for mode in MODES:
        rs = rows.get(mode, [])
        if not rs:
            continue
        ac = _mean([r["n_cand_cols"] for r in rs])
        red = (1 - ac / base_cols) if (base_cols and ac is not None) else None
        b3.append([mode, _fmt(ac, "f2"), _fmt(_mean([r["n_cand_tables"] for r in rs]), "f2"),
                   _fmt(_mean([r["prompt_tokens"] for r in rs]), "f2"),
                   _fmt(_mean([r["prompt_chars"] for r in rs]), "f2"), _fmt(red, "pct")])
        js.setdefault(mode, {})["context"] = {
            "avg_cols": ac, "avg_prompt_tokens": _mean([r["prompt_tokens"] for r in rs]),
            "col_reduction_vs_baseline": red,
        }
    L += _table(hdr3, b3, w3)
    L.append(
        "\n  CARA MEMBACA: AvgCols/AvgTables = rata-rata jumlah kolom/tabel yang ditampilkan ke LLM pada prompt SQL;\n"
        "  AvgPromptTok = rata-rata token prompt SQL generation (tidak termasuk token tahap reasoning QD);\n"
        "  AvgPromptChars = panjang karakter prompt; Reduksi Kolom = 1 - (AvgCols mode / AvgCols baseline).\n"
        "  Baseline memakai seluruh skema, sehingga reduksi positif berarti SPLADE mempersempit konteks."
    )

    # ---- C. Latensi SPLADE -------------------------------------------------
    L.append("\n  " + "-" * 70)
    L.append("  Latensi Tahap SPLADE (detik)")
    L.append("  " + "-" * 70)
    hdr4 = ["Mode", "Difficulty", "Mean", "Median", "P95"]
    w4 = [16, 24, 10, 10, 10]
    b4 = []
    for mode in SPLADE_MODES:
        rs = rows.get(mode, [])
        for diff in _levels():
            xs = sorted(_vals(_subset(rs, diff), "splade_latency_s"))
            if not xs:
                continue
            p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
            b4.append([mode, _lbl(diff), _fmt(_mean(xs), "f2"), _fmt(_median(xs), "f2"), _fmt(p95, "f2")])
    L += _table(hdr4, b4, w4)
    L.append(
        "\n  CARA MEMBACA: waktu (detik) tahap retrieval SPLADE saja (field splade_latency_s). Median = nilai tengah,\n"
        "  P95 = 95% query selesai dalam waktu ini atau lebih cepat. Mean jauh di atas Median berarti ada outlier lambat."
    )

    # ---- D. Efek SPLADE terhadap EX (paired) -------------------------------
    L.append("\n  " + "-" * 70)
    L.append("  Kontribusi SPLADE terhadap EX (paired, McNemar exact)")
    L.append("  " + "-" * 70)
    L += _paired_block(rows, SPLADE_PAIRS, "SPLADE", js, "splade_effect")
    return "\n".join(L), js


def _paired_block(rows, pairs, tag, js, key) -> List[str]:
    L: List[str] = []
    hdr = ["Difficulty", "EX kontrol", "EX metode", "Delta", "Perbaikan", "Regresi", "p-value"]
    w = [24, 12, 12, 10, 11, 9, 9]
    for m_on, m_off, label in pairs:
        a_rs, b_rs = rows.get(m_off, []), rows.get(m_on, [])
        L.append(f"\n  [{label}]")
        if not a_rs or not b_rs:
            L.append("  [DATA TIDAK TERSEDIA]")
            continue
        body = []
        out = {}
        for diff in _levels():
            a, b = _ex_map(a_rs, diff), _ex_map(b_rs, diff)
            n11, n10, n01, n00, p = _mcnemar(a, b)
            ea = sum(a.values()) / len(a) if a else None
            eb = sum(b.values()) / len(b) if b else None
            dl = (eb - ea) if (ea is not None and eb is not None) else None
            body.append([_lbl(diff), _fmt(ea, "pct"), _fmt(eb, "pct"),
                         ("N/A" if dl is None else f"{dl * 100:+.2f}pp"), n01, n10, f"{p:.4f}"])
            out[_lbl(diff)] = {"ex_control": ea, "ex_method": eb, "improved": n01,
                               "regressed": n10, "p_value": p}
        L += _table(hdr, body, w)
        js.setdefault(m_on, {})[key + "_vs_" + m_off] = out
    L.append(
        "\n  CARA MEMBACA TABEL:\n"
        "    EX kontrol : EX Rate konfigurasi TANPA metode yang diuji (pembanding).\n"
        "    EX metode  : EX Rate konfigurasi DENGAN metode yang diuji.\n"
        "    Delta      : EX metode - EX kontrol dalam poin persentase (pp). Positif = metode membantu.\n"
        "    Perbaikan  : jumlah query yang salah di kontrol tetapi benar di metode.\n"
        "    Regresi    : jumlah query yang benar di kontrol tetapi salah di metode.\n"
        "    p-value    : uji McNemar exact pada Perbaikan vs Regresi. p < 0.05 = perbedaan signifikan secara statistik;\n"
        "                 p >= 0.05 = selisih bisa terjadi karena kebetulan (n per kategori hanya 25, uji lemah).\n"
        f"    Perbaikan = kontrol salah, metode {tag} benar; Regresi = kontrol benar, metode {tag} salah."
    )
    return L


# =============================================================================
# Report: Query Decomposition
# =============================================================================

def report_qd(rows: Dict[str, List[Dict]]) -> Tuple[str, Dict[str, Any]]:
    L: List[str] = []
    js: Dict[str, Any] = {}
    L.append(
        "\n  Mengevaluasi Query Decomposition (QD) sebagai tahap reasoning yang menghasilkan langkah-langkah\n"
        "  (Steps) bagi SQL generator. Mode berbasis QD: qd_splade & only_qd.\n"
        "  Grounding Tabel/Kolom = fraksi tabel/kolom Gold yang disebut pada teks langkah (heuristik leksikal,\n"
        "  snake_case dinormalisasi ke spasi); ini proksi keselarasan langkah dengan skema, bukan ground truth.\n"
    )

    for mode in QD_MODES:
        rs = rows.get(mode, [])
        L.append("  " + "-" * 70)
        L.append(f"  Mode: {mode.upper()}")
        L.append("  " + "-" * 70)
        if not rs:
            L.append("  [DATA TIDAK TERSEDIA]")
            continue
        hdr = ["Difficulty", "n", "ParseRate", "AvgSteps", "AvgWords", "TblGround",
               "ColGround", "ReasonLat(s)", "EX|parse ok"]
        w = [24, 5, 11, 10, 10, 11, 11, 13, 12]
        body = []
        js.setdefault(mode, {})["qd"] = {}
        for diff in _levels():
            sub = _subset(rs, diff)
            pr = _rate([r["decomp_parse_ok"] for r in sub])
            ns = _mean([r["n_steps"] for r in sub])
            aw = _mean([r["steps_words"] for r in sub])
            tg = _mean(_vals(sub, "gold_table_mention"))
            cg = _mean(_vals(sub, "gold_col_mention"))
            rl = _mean(_vals(sub, "reasoning_latency_s"))
            ok = [r for r in sub if r["decomp_parse_ok"]]
            exo = _rate([r["ex"] for r in ok])
            body.append([_lbl(diff), len(sub), _fmt(pr, "pct"), _fmt(ns, "f2"), _fmt(aw, "f2"),
                         _fmt(tg), _fmt(cg), _fmt(rl, "f2"), _fmt(exo, "pct")])
            js[mode]["qd"][_lbl(diff)] = {
                "n": len(sub), "parse_rate": pr, "avg_steps": ns, "avg_step_words": aw,
                "table_grounding": tg, "col_grounding": cg, "reasoning_latency_s": rl,
                "ex_given_parse_ok": exo,
            }
        L += _table(hdr, body, w)
        L.append(
            "\n  CARA MEMBACA TABEL (per kolom):\n"
            "    n            : jumlah pertanyaan pada kategori tersebut.\n"
            "    ParseRate    : % keluaran LLM tahap QD yang berhasil di-parse menjadi daftar langkah (decomp_parse_ok).\n"
            "                   Jika gagal, SQL generator berjalan tanpa blok Steps.\n"
            "    AvgSteps     : rata-rata jumlah langkah hasil dekomposisi (hanya dari parse yang berhasil terisi).\n"
            "    AvgWords     : rata-rata jumlah kata pada seluruh langkah (proksi panjang/detail reasoning).\n"
            "    TblGround    : rata-rata fraksi tabel Gold yang disebut di teks langkah (heuristik kata kunci).\n"
            "    ColGround    : rata-rata fraksi kolom Gold yang disebut di teks langkah (heuristik kata kunci).\n"
            "    ReasonLat(s) : rata-rata waktu tahap QD dalam detik.\n"
            "    EX|parse ok  : EX Rate hanya pada query yang parse-nya berhasil.\n"
            "    Catatan: Grounding hanya proksi; langkah bisa benar secara makna walau tidak menyebut nama kolom persis."
        )
        bad = [r for r in rs if r["decomp_parse_ok"] is False]
        good = [r for r in rs if r["decomp_parse_ok"]]
        L.append(
            f"\n  EX jika parse OK     : {_fmt(_rate([r['ex'] for r in good]), 'pct')} (n={len(good)})"
            f"\n  EX jika parse GAGAL  : {_fmt(_rate([r['ex'] for r in bad]), 'pct')} (n={len(bad)})"
        )

        # Dampak grounding terhadap EX
        hi = [r for r in rs if (r["gold_col_mention"] or 0) >= 0.5]
        lo = [r for r in rs if r["gold_col_mention"] is not None and r["gold_col_mention"] < 0.5]
        L.append(
            f"  EX jika ColGround >= 0.5 : {_fmt(_rate([r['ex'] for r in hi]), 'pct')} (n={len(hi)})"
            f"\n  EX jika ColGround <  0.5 : {_fmt(_rate([r['ex'] for r in lo]), 'pct')} (n={len(lo)})"
        )

        # Korelasi jumlah langkah vs kompleksitas Gold
        xs = [r["n_steps"] for r in rs if r["n_gold_cols"] or r["n_gold_tables"]]
        ys = [r["n_gold_cols"] + r["n_gold_tables"] for r in rs if r["n_gold_cols"] or r["n_gold_tables"]]
        rho = spearman([float(x) for x in xs], [float(y) for y in ys])
        L.append(
            f"  Korelasi Spearman (jumlah langkah vs #tabel+#kolom Gold): {_fmt(rho)}\n"
        )
        js[mode]["qd"]["spearman_steps_vs_gold_complexity"] = rho

    # ---- Overhead QD -------------------------------------------------------
    L.append("  " + "-" * 70)
    L.append("  Overhead QD (latensi & token prompt) vs kontrol tanpa QD")
    L.append("  " + "-" * 70)
    hdr2 = ["Pasangan", "ReasonLat(s)", "TotalLat QD", "TotalLat ctrl", "PromptTok QD", "PromptTok ctrl"]
    w2 = [32, 13, 13, 14, 14, 15]
    b2 = []
    for m_on, m_off, _ in QD_PAIRS:
        a, b = rows.get(m_off, []), rows.get(m_on, [])
        if not a or not b:
            continue
        b2.append([f"{m_on} vs {m_off}",
                   _fmt(_mean(_vals(b, "reasoning_latency_s")), "f2"),
                   _fmt(_mean(_vals(b, "total_latency_s")), "f2"),
                   _fmt(_mean(_vals(a, "total_latency_s")), "f2"),
                   _fmt(_mean([r["prompt_tokens"] for r in b]), "f2"),
                   _fmt(_mean([r["prompt_tokens"] for r in a]), "f2")])
    L += _table(hdr2, b2, w2)
    L.append(
        "\n  CARA MEMBACA: ReasonLat = rata-rata waktu tahap QD; TotalLat QD/ctrl = rata-rata total latensi pipeline\n"
        "  dengan/tanpa QD (detik); PromptTok QD/ctrl = rata-rata token prompt SQL generation dengan/tanpa blok Steps.\n"
        "  Selisih TotalLat menunjukkan biaya waktu QD; selisih PromptTok menunjukkan tambahan konteks dari Steps."
    )

    # ---- Efek QD terhadap EX (paired) -------------------------------------
    L.append("\n  " + "-" * 70)
    L.append("  Kontribusi QD terhadap EX (paired, McNemar exact)")
    L.append("  " + "-" * 70)
    L += _paired_block(rows, QD_PAIRS, "QD", js, "qd_effect")
    return "\n".join(L), js


# =============================================================================
# Report: Perbandingan SPLADE vs QD (head-to-head)
# =============================================================================

def _load_detail_csv() -> Dict[Tuple[str, int], Dict[str, Any]]:
    """EM / F1 / schema_valid per test dari detail CSV evaluasi (hasil evaluasi_q1_final)."""
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    path = OUT_DIR / "evaluasi_q1_all_modes_detail.csv"
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out[(r["mode"], int(r["test_id"]))] = {
                    "em": str(r.get("exact_match", "")).strip() in ("1", "1.0", "True", "true"),
                    "f1": float(r.get("f1") or 0.0),
                    "schema": str(r.get("schema_valid", "")).strip() in ("1", "1.0", "True", "true"),
                }
            except (KeyError, ValueError):
                continue
    return out


def report_comparison(rows: Dict[str, List[Dict]]) -> Tuple[str, Dict[str, Any]]:
    L: List[str] = []
    js: Dict[str, Any] = {}
    det = _load_detail_csv()
    for m in MODES:
        for r in rows.get(m, []):
            d = det.get((m, r["test_id"]), {})
            r["em"] = d.get("em")
            r["f1"] = d.get("f1")
            r["schema_ok"] = d.get("schema")

    L.append(
        "\n  Membandingkan kontribusi SPLADE dan QD secara langsung. Empat konfigurasi:\n"
        "    baseline    = tanpa SPLADE, tanpa QD (pembanding)\n"
        "    only_splade = hanya SPLADE\n"
        "    only_qd     = hanya QD\n"
        "    qd_splade   = SPLADE + QD (pipeline penuh)\n"
        "  Sumber EX dari JSONL inferensi; EM/F1/Schema dari evaluasi_q1_all_modes_detail.csv.\n"
    )

    # ---- A. Tabel metrik 4 mode berdampingan -------------------------------
    for diff in _levels():
        L.append(f"  [{_lbl(diff)}]")
        hdr = ["Metrik"] + ["baseline", "only_splade", "only_qd", "qd_splade"]
        w = [34, 14, 14, 14, 14]
        body = []

        def _row(label, fn, kind):
            cells = []
            for m in ["baseline", "only_splade", "only_qd", "qd_splade"]:
                sub = _subset(rows.get(m, []), diff)
                cells.append(_fmt(fn(sub), kind) if sub else "N/A")
            body.append([label] + cells)

        _row("EX Rate", lambda s: _rate([r["ex"] for r in s]), "pct")
        _row("EM Rate", lambda s: _rate([r["em"] for r in s]), "pct")
        _row("Component F1 (rata-rata/query)", lambda s: _mean(_vals(s, "f1")), "f4")
        _row("Schema Valid", lambda s: _rate([r["schema_ok"] for r in s]), "pct")
        _row("Total Latensi (s)", lambda s: _mean(_vals(s, "total_latency_s")), "f2")
        _row("Prompt Token (SQL gen)", lambda s: _mean([r["prompt_tokens"] for r in s]), "f2")
        L += _table(hdr, body, w)
        L.append("")
    L.append(
        "  CARA MEMBACA: setiap blok = satu kategori kesulitan; kolom = konfigurasi. Bandingkan baris yang sama\n"
        "  antar kolom. EX = hasil eksekusi sama dengan Gold; EM = seluruh komponen SQL identik dengan Gold;\n"
        "  F1 = rata-rata F1 komponen SQL per query; Schema Valid = SQL hanya memakai tabel/kolom yang ada.\n"
    )

    # ---- B. Kontribusi vs baseline + sinergi -------------------------------
    L.append("  " + "-" * 70)
    L.append("  Kontribusi Masing-masing Metode terhadap Baseline (delta EX, poin persentase)")
    L.append("  " + "-" * 70)
    hdr = ["Difficulty", "SPLADE", "QD", "SPLADE+QD", "Aditif (S+Q)", "Sinergi"]
    w = [24, 11, 11, 12, 14, 10]
    body = []
    for diff in _levels():
        def ex(m):
            s = _subset(rows.get(m, []), diff)
            return _rate([r["ex"] for r in s]) if s else None
        b, s_, q_, f_ = ex("baseline"), ex("only_splade"), ex("only_qd"), ex("qd_splade")
        if None in (b, s_, q_, f_):
            continue
        ds, dq, df = (s_ - b) * 100, (q_ - b) * 100, (f_ - b) * 100
        body.append([_lbl(diff), f"{ds:+.2f}", f"{dq:+.2f}", f"{df:+.2f}",
                     f"{ds + dq:+.2f}", f"{df - (ds + dq):+.2f}"])
        js.setdefault("contribution", {})[_lbl(diff)] = {
            "splade_pp": ds, "qd_pp": dq, "full_pp": df, "synergy_pp": df - (ds + dq)}
    L += _table(hdr, body, w)
    L.append(
        "\n  CARA MEMBACA: SPLADE = EX only_splade - EX baseline; QD = EX only_qd - EX baseline; SPLADE+QD =\n"
        "  EX qd_splade - EX baseline. Aditif = SPLADE + QD (hasil jika efeknya saling menjumlah). Sinergi =\n"
        "  SPLADE+QD - Aditif: positif = kombinasi lebih baik dari jumlah efek tunggal (saling melengkapi);\n"
        "  negatif = tumpang tindih/saling mengganggu.\n"
    )

    # ---- C. Head-to-head SPLADE vs QD (paired) -----------------------------
    L.append("  " + "-" * 70)
    L.append("  Head-to-Head: SPLADE Only vs QD Only (paired McNemar, EX)")
    L.append("  " + "-" * 70)
    hdr = ["Difficulty", "EX SPLADE", "EX QD", "Delta", "SPLADE saja", "QD saja", "p-value"]
    w = [24, 11, 10, 10, 13, 10, 9]
    body = []
    for diff in _levels():
        a, b = _ex_map(rows.get("only_qd", []), diff), _ex_map(rows.get("only_splade", []), diff)
        if not a or not b:
            continue
        n11, n10, n01, n00, p = _mcnemar(a, b)  # n01: SPLADE benar & QD salah
        ea, eb = sum(a.values()) / len(a), sum(b.values()) / len(b)
        body.append([_lbl(diff), _fmt(eb, "pct"), _fmt(ea, "pct"), f"{(eb - ea) * 100:+.2f}pp",
                     n01, n10, f"{p:.4f}"])
        js.setdefault("head_to_head", {})[_lbl(diff)] = {
            "ex_splade": eb, "ex_qd": ea, "splade_only_correct": n01,
            "qd_only_correct": n10, "p_value": p}
    L += _table(hdr, body, w)
    L.append(
        "\n  CARA MEMBACA: Delta = EX SPLADE - EX QD (positif = SPLADE lebih baik). 'SPLADE saja' = jumlah query\n"
        "  yang benar hanya di SPLADE Only; 'QD saja' = benar hanya di QD Only. p < 0.05 = beda signifikan.\n"
    )

    # ---- D. Komplementaritas -----------------------------------------------
    L.append("  " + "-" * 70)
    L.append("  Komplementaritas: query yang benar (EX) pada tiap kombinasi metode")
    L.append("  " + "-" * 70)
    ids = sorted(set(_ex_map(rows.get("only_splade", []))) & set(_ex_map(rows.get("only_qd", [])))
                 & set(_ex_map(rows.get("baseline", []))))
    s_map, q_map, b_map = (_ex_map(rows[m]) for m in ("only_splade", "only_qd", "baseline"))
    f_map = _ex_map(rows.get("qd_splade", []))
    cats = {
        "Benar di SPLADE & QD (keduanya)": sum(1 for i in ids if s_map[i] and q_map[i]),
        "Benar hanya di SPLADE": sum(1 for i in ids if s_map[i] and not q_map[i]),
        "Benar hanya di QD": sum(1 for i in ids if q_map[i] and not s_map[i]),
        "Salah di SPLADE & QD": sum(1 for i in ids if not s_map[i] and not q_map[i]),
        "Salah di baseline, benar di SPLADE ATAU QD": sum(
            1 for i in ids if not b_map[i] and (s_map[i] or q_map[i])),
        "  ...dan juga benar di pipeline penuh": sum(
            1 for i in ids if not b_map[i] and (s_map[i] or q_map[i]) and f_map.get(i)),
        "Oracle (benar di salah satu dari SPLADE/QD/penuh/baseline)": sum(
            1 for i in ids if s_map[i] or q_map[i] or b_map[i] or f_map.get(i)),
    }
    for k, v in cats.items():
        L.append(f"    {k:<62}: {v}")
    js["complementarity"] = cats
    L.append(
        "\n  CARA MEMBACA: jika 'hanya di SPLADE' dan 'hanya di QD' sama-sama > 0, kedua metode memperbaiki query\n"
        "  yang berbeda (saling melengkapi). Oracle = batas atas EX bila selalu memilih konfigurasi terbaik per query.\n"
    )

    # ---- E. Perbandingan metrik tahap (stage-level) ------------------------
    L.append("  " + "-" * 70)
    L.append("  Ringkasan Metrik Tahap: SPLADE (retrieval) vs QD (reasoning)")
    L.append("  " + "-" * 70)
    sp, qd = rows.get("only_splade", []), rows.get("only_qd", [])
    hdr = ["Aspek", "SPLADE (only_splade)", "QD (only_qd)"]
    w = [40, 40, 32]
    body = [
        ["Kualitas tahap (utama)", f"ColRecall {_fmt(_mean(_vals(sp, 'col_recall')))}",
         f"ParseRate {_fmt(_rate([r['decomp_parse_ok'] for r in qd]), 'pct')}"],
        ["Kualitas tahap (pendukung)", f"TblRecall {_fmt(_mean(_vals(sp, 'table_recall')))}",
         f"ColGround {_fmt(_mean(_vals(qd, 'gold_col_mention')))}"],
        ["Latensi tahap (s)", _fmt(_mean(_vals(sp, "splade_latency_s")), "f2"),
         _fmt(_mean(_vals(qd, "reasoning_latency_s")), "f2")],
        ["Total latensi pipeline (s)", _fmt(_mean(_vals(sp, "total_latency_s")), "f2"),
         _fmt(_mean(_vals(qd, "total_latency_s")), "f2")],
        ["EX Rate", _fmt(_rate([r["ex"] for r in sp]), "pct"), _fmt(_rate([r["ex"] for r in qd]), "pct")],
        ["EX saat tahap sukses",
         f"{_fmt(_rate([r['ex'] for r in sp if r['col_full_hit']]), 'pct')} (retrieval lengkap)",
         f"{_fmt(_rate([r['ex'] for r in qd if r['decomp_parse_ok']]), 'pct')} (parse OK)"],
        ["EX saat tahap gagal",
         f"{_fmt(_rate([r['ex'] for r in sp if r['col_full_hit'] is False]), 'pct')} (ada kolom terlewat)",
         f"{_fmt(_rate([r['ex'] for r in qd if r['decomp_parse_ok'] is False]), 'pct')} (parse gagal)"],
    ]
    L += _table(hdr, body, w)
    L.append(
        "\n  CARA MEMBACA: baris 'EX saat tahap sukses/gagal' menunjukkan seberapa besar keberhasilan tiap tahap\n"
        "  memengaruhi hasil akhir; selisih sukses vs gagal yang besar = tahap tersebut penentu kualitas.\n"
    )
    return "\n".join(L), js


# =============================================================================
# Output
# =============================================================================

def write_detail_csv(path: Path, rows: Dict[str, List[Dict]]) -> None:
    cols = ["test_id", "mode", "difficulty", "ex", "n_gold_tables", "n_gold_cols",
            "n_cand_tables", "n_cand_cols", "col_recall", "table_recall", "col_precision",
            "col_full_hit", "table_full_hit", "missed_cols", "legacy_splade_recall",
            "decomp_parse_ok", "n_steps", "steps_words", "gold_table_mention",
            "gold_col_mention", "splade_latency_s", "reasoning_latency_s",
            "total_latency_s", "prompt_tokens"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for m in MODES:
            for r in rows.get(m, []):
                w.writerow(r)


def build_sections() -> Tuple[str, str, str, Dict[str, Any], Dict[str, List[Dict]]]:
    rows = build_rows()
    s_txt, s_js = report_splade(rows)
    q_txt, q_js = report_qd(rows)
    c_txt, c_js = report_comparison(rows)
    merged: Dict[str, Any] = {}
    for js in (s_js, q_js):
        for m, v in js.items():
            merged.setdefault(m, {}).update(v)
    merged["comparison_splade_vs_qd"] = c_js
    return s_txt, q_txt, c_txt, merged, rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s_txt, q_txt, c_txt, js, rows = build_sections()
    bar = "=" * 70
    report = "\n".join([
        bar, "  Stage Analysis — SPLADE & Query Decomposition", bar,
        "\n" + bar, "  PART A — SPLADE Retrieval Performance", bar, s_txt,
        "\n" + bar, "  PART B — Query Decomposition Performance", bar, q_txt,
        "\n" + bar, "  PART C — Perbandingan SPLADE vs QD", bar, c_txt, "",
    ])
    (OUT_DIR / "stage_analysis_qd_splade.txt").write_text(report, encoding="utf-8")
    (OUT_DIR / "stage_analysis_qd_splade.json").write_text(
        json.dumps(js, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_detail_csv(OUT_DIR / "stage_analysis_detail.csv", rows)
    print(f"[Done] {OUT_DIR / 'stage_analysis_qd_splade.txt'}")


if __name__ == "__main__":
    main()
