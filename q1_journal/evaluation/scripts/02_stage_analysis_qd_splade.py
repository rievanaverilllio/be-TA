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
BASE_DIR     = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("script", "scripts") else SCRIPT_DIR
PROJECT_ROOT = BASE_DIR.parent.parent
INFER_DIR    = PROJECT_ROOT / "q1_journal" / "inference" / "q1_results"
RESULTS_DIR  = BASE_DIR / "results"
OUT_DIR      = RESULTS_DIR / "03_stage_splade_qd"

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
    """Import 01_evaluate_all_modes untuk memakai parser SQL & skema yang sama."""
    spec = importlib.util.spec_from_file_location(
        "evaluasi_q1_final", SCRIPT_DIR / "01_evaluate_all_modes.py"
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

MODE_DISPLAY = {
    "baseline":    "Baseline",
    "only_splade": "SPLADE",
    "only_qd":     "QD",
    "qd_splade":   "QD + SPLADE",
}
DISPLAY_MODE_ORDER = ["baseline", "only_splade", "only_qd", "qd_splade"]


def _box_table(
    headers: List[str],
    rows_data: List[List[Any]],
    alignments: Optional[List[str]] = None,
    sep_before_last: bool = False,
) -> List[str]:
    """Render clean ASCII boxed table (+---+---+) with auto-fitted column widths."""
    str_rows = [[str(c) for c in r] for r in rows_data]
    n_cols = len(headers)
    widths = [len(str(h)) for h in headers]
    for r in str_rows:
        for i, c in enumerate(r):
            if i < n_cols:
                widths[i] = max(widths[i], len(c))
    if alignments is None:
        alignments = ["<"] + [">"] * (n_cols - 1)

    def _hline() -> str:
        return "  +" + "+".join("-" * (w + 2) for w in widths) + "+"

    def _fmt_row(cells: List[str]) -> str:
        parts = []
        for i, (c, w) in enumerate(zip(cells, widths)):
            al = alignments[i] if i < len(alignments) else "<"
            parts.append(f" {c:{al}{w}} ")
        return "  |" + "|".join(parts) + "|"

    out = [_hline(), _fmt_row([str(h) for h in headers]), _hline()]
    for idx, r in enumerate(str_rows):
        if sep_before_last and idx == len(str_rows) - 1 and len(str_rows) > 1:
            out.append(_hline())
        out.append(_fmt_row(r))
    out.append(_hline())
    return out


def _table(header: List[str], rows: List[List[str]], widths: List[int]) -> List[str]:
    return _box_table(header, rows)


def _short_diff(diff: Optional[str]) -> str:
    if diff is None:
        return "KESELURUHAN"
    return "Extra / Nested" if diff == "Extra (Nested Query)" else diff


def report_splade(rows: Dict[str, List[Dict]]) -> Tuple[str, Dict[str, Any]]:
    L: List[str] = []
    js: Dict[str, Any] = {}
    L.append(
        "  Catatan: Hasil seleksi top-10 kolom SPLADE identik pada konfigurasi SPLADE\n"
        "  dan QD + SPLADE karena retrieval dilakukan sebelum dekomposisi.\n"
        "  Seluruh kolom acuan di-resolve terhadap skema db.sql (termasuk kolom tanpa\n"
        "  prefix tabel), sehingga lebih ketat daripada metrik LegacyRc bawaan.\n"
    )

    # Hitung JSON untuk kedua mode SPLADE agar kompatibel dengan downstream
    for mode in SPLADE_MODES:
        rs = rows.get(mode, [])
        if not rs:
            continue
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
            js[mode]["splade"][_lbl(diff)] = {
                "n": len(sub), "col_recall": cr, "table_recall": tr,
                "col_precision": cp, "col_full_hit_rate": fh,
                "table_full_hit_rate": tf, "avg_candidate_cols": ac, "legacy_recall": lg,
            }
        full = [r for r in rs if r["col_full_hit"] is True]
        part = [r for r in rs if r["col_full_hit"] is False]
        js[mode]["ex_by_retrieval"] = {
            "full_hit": {"n": len(full), "ex": _rate([r["ex"] for r in full])},
            "miss": {"n": len(part), "ex": _rate([r["ex"] for r in part])},
        }

    # ---- 1.1 Kualitas Retrieval SPLADE (1 tabel bersih tanpa duplikasi) ----
    ref_mode = "only_splade" if rows.get("only_splade") else "qd_splade"
    ref_rs = rows.get(ref_mode, [])
    L.append("  1.1 Kualitas Retrieval SPLADE per Tingkat Kesulitan (k = 10 kolom)")
    if ref_rs:
        hdr = ["Kesulitan", "n", "ColRec", "TblRec", "ColPrec", "ColFullHit", "TblFullHit", "LegacyRc"]
        body = []
        for diff in _levels():
            d = js[ref_mode]["splade"][_lbl(diff)]
            body.append([
                _short_diff(diff), d["n"], _fmt(d["col_recall"]), _fmt(d["table_recall"]),
                _fmt(d["col_precision"]), _fmt(d["col_full_hit_rate"], "pct"),
                _fmt(d["table_full_hit_rate"], "pct"), _fmt(d["legacy_recall"]),
            ])
        L += _box_table(hdr, body, sep_before_last=True)
    else:
        L.append("  [DATA TIDAK TERSEDIA]")

    # ---- 1.2 Dampak Kelengkapan Retrieval terhadap EX (gabungan 2 mode) ----
    L.append("\n  1.2 Dampak Kelengkapan Retrieval terhadap EX (Sumber Tabel 4)")
    sp_rs = rows.get("only_splade", [])
    qs_rs = rows.get("qd_splade", [])
    sp_full = [r for r in sp_rs if r["col_full_hit"] is True]
    sp_miss = [r for r in sp_rs if r["col_full_hit"] is False]
    qs_full = [r for r in qs_rs if r["col_full_hit"] is True]
    qs_miss = [r for r in qs_rs if r["col_full_hit"] is False]

    def _ex_cnt(sub: List[Dict]) -> str:
        if not sub:
            return "N/A"
        hits = sum(1 for r in sub if r["ex"] is True)
        return f"{hits / len(sub) * 100:5.2f}% ({hits}/{len(sub)})"

    L += _box_table(
        ["Kondisi Retrieval Kolom Acuan", "n", "EX (SPLADE)", "EX (QD + SPLADE)"],
        [
            ["Seluruh kolom acuan terambil", len(sp_full), _ex_cnt(sp_full), _ex_cnt(qs_full)],
            ["Ada kolom acuan terlewat",     len(sp_miss), _ex_cnt(sp_miss), _ex_cnt(qs_miss)],
        ],
        alignments=["<", ">", ">", ">"],
    )
    if sp_full and sp_miss and qs_full and qs_miss:
        d_sp = (_rate([r["ex"] for r in sp_full]) - _rate([r["ex"] for r in sp_miss])) * 100
        d_qs = (_rate([r["ex"] for r in qs_full]) - _rate([r["ex"] for r in qs_miss])) * 100
        L.append(f"  Selisih EX lengkap vs terlewat: {d_sp:+.2f} pp (SPLADE) dan {d_qs:+.2f} pp (QD + SPLADE).")

    # ---- 1.3 Kolom Acuan Paling Sering Terlewat (1 daftar ringkas) ---------
    miss_cnt: Dict[str, int] = {}
    for r in ref_rs:
        for c in filter(None, r["missed_cols"].split("|")):
            miss_cnt[c] = miss_cnt.get(c, 0) + 1
    top = sorted(miss_cnt.items(), key=lambda kv: -kv[1])[:8]
    if top:
        L.append("\n  1.3 Kolom Acuan yang Paling Sering Terlewat oleh SPLADE (Top 8)")
        for idx_m, (c, cnt) in enumerate(top, 1):
            L.append(f"    {idx_m}. {c:<40} : {cnt:>2}x terlewat")

    # ---- 1.4 Efisiensi Konteks Skema & Latensi SPLADE ----------------------
    L.append("\n  1.4 Efisiensi Konteks Skema & Latensi Tahap SPLADE")
    base = rows.get("baseline", [])
    base_cols = _mean([r["n_cand_cols"] for r in base]) if base else None
    b3 = []
    for mode in DISPLAY_MODE_ORDER:
        rs = rows.get(mode, [])
        if not rs:
            continue
        ac = _mean([r["n_cand_cols"] for r in rs])
        red = (1 - ac / base_cols) if (base_cols and ac is not None) else None
        b3.append([
            MODE_DISPLAY[mode], _fmt(ac, "f2"), _fmt(_mean([r["n_cand_tables"] for r in rs]), "f2"),
            _fmt(_mean([r["prompt_tokens"] for r in rs]), "f2"),
            _fmt(_mean([r["prompt_chars"] for r in rs]), "f2"), _fmt(red, "pct"),
        ])
        js.setdefault(mode, {})["context"] = {
            "avg_cols": ac, "avg_prompt_tokens": _mean([r["prompt_tokens"] for r in rs]),
            "col_reduction_vs_baseline": red,
        }
    L += _box_table(
        ["Konfigurasi", "AvgCols", "AvgTables", "PromptTok", "PromptChar", "Reduksi Kolom"],
        b3,
    )

    L.append("\n  Latensi Tahap SPLADE Saja (detik):")
    b4 = []
    for mode in ["only_splade", "qd_splade"]:
        rs = rows.get(mode, [])
        first = True
        for diff in _levels():
            xs = sorted(_vals(_subset(rs, diff), "splade_latency_s"))
            if not xs:
                continue
            p95 = xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]
            b4.append([
                MODE_DISPLAY[mode] if first else "",
                _short_diff(diff), _fmt(_mean(xs), "f2"), _fmt(_median(xs), "f2"), _fmt(p95, "f2"),
            ])
            first = False
    L += _box_table(
        ["Konfigurasi", "Kesulitan", "Mean", "Median", "P95"],
        b4,
        alignments=["<", "<", ">", ">", ">"],
    )

    # ---- 1.5 Efek SPLADE terhadap EX (paired) ------------------------------
    L.append("\n  1.5 Efek SPLADE terhadap EX (Paired McNemar Exact)")
    L += _paired_block(rows, [SPLADE_PAIRS[1], SPLADE_PAIRS[0]], "SPLADE", js, "splade_effect")
    return "\n".join(L), js


def _paired_block(rows, pairs, tag, js, key) -> List[str]:
    L: List[str] = []
    for idx_p, (m_on, m_off, label) in enumerate(pairs):
        a_rs, b_rs = rows.get(m_off, []), rows.get(m_on, [])
        tag_letter = chr(ord("A") + idx_p)
        L.append(f"\n  {tag_letter}) {MODE_DISPLAY.get(m_on, m_on)} vs {MODE_DISPLAY.get(m_off, m_off)} ({label.split('(', 1)[-1].rstrip(')')})")
        if not a_rs or not b_rs:
            L.append("  [DATA TIDAK TERSEDIA]")
            continue
        hdr = ["Kesulitan", MODE_DISPLAY.get(m_off, m_off), MODE_DISPLAY.get(m_on, m_on),
               "Delta", "Perbaikan", "Regresi", "p-value"]
        body = []
        out = {}
        for diff in _levels():
            a, b = _ex_map(a_rs, diff), _ex_map(b_rs, diff)
            n11, n10, n01, n00, p = _mcnemar(a, b)
            ea = sum(a.values()) / len(a) if a else None
            eb = sum(b.values()) / len(b) if b else None
            dl = (eb - ea) if (ea is not None and eb is not None) else None
            body.append([
                _short_diff(diff), _fmt(ea, "pct"), _fmt(eb, "pct"),
                ("N/A" if dl is None else f"{dl * 100:+.2f}pp"), n01, n10, f"{p:.4f}",
            ])
            out[_lbl(diff)] = {"ex_control": ea, "ex_method": eb, "improved": n01,
                               "regressed": n10, "p_value": p}
        L += _box_table(hdr, body, sep_before_last=True)
        js.setdefault(m_on, {})[key + "_vs_" + m_off] = out
    return L


# =============================================================================
# Report: Query Decomposition
# =============================================================================

def report_qd(rows: Dict[str, List[Dict]]) -> Tuple[str, Dict[str, Any]]:
    L: List[str] = []
    js: Dict[str, Any] = {}
    L.append(
        "  Catatan: Plan dekomposisi (Steps) identik pada konfigurasi QD dan QD + SPLADE\n"
        "  karena plan dibangkitkan dari pertanyaan saja (sebelum generasi SQL).\n"
    )

    # Hitung JSON untuk kedua mode QD
    for mode in QD_MODES:
        rs = rows.get(mode, [])
        if not rs:
            continue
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
            js[mode]["qd"][_lbl(diff)] = {
                "n": len(sub), "parse_rate": pr, "avg_steps": ns, "avg_step_words": aw,
                "table_grounding": tg, "col_grounding": cg, "reasoning_latency_s": rl,
                "ex_given_parse_ok": exo,
            }
        xs = [r["n_steps"] for r in rs if r["n_gold_cols"] or r["n_gold_tables"]]
        ys = [r["n_gold_cols"] + r["n_gold_tables"] for r in rs if r["n_gold_cols"] or r["n_gold_tables"]]
        js[mode]["qd"]["spearman_steps_vs_gold_complexity"] = spearman([float(x) for x in xs], [float(y) for y in ys])

    # ---- 2.1 Tabel Gabungan Parsing & Grounding QD -------------------------
    L.append("  2.1 Kualitas Parsing & Grounding QD per Tingkat Kesulitan")
    qd_js = js.get("only_qd", {}).get("qd", {})
    qs_js = js.get("qd_splade", {}).get("qd", {})
    ref_js = qd_js or qs_js
    if ref_js:
        hdr = ["Kesulitan", "n", "ParseRate", "AvgSteps", "AvgWords", "TblGrnd", "ColGrnd", "EX|OK (QD)", "EX|OK (QD+S)"]
        body = []
        for diff in _levels():
            k = _lbl(diff)
            d = ref_js[k]
            ex_qd = _fmt(qd_js[k]["ex_given_parse_ok"], "pct") if k in qd_js else "N/A"
            ex_qs = _fmt(qs_js[k]["ex_given_parse_ok"], "pct") if k in qs_js else "N/A"
            body.append([
                _short_diff(diff), d["n"], _fmt(d["parse_rate"], "pct"), _fmt(d["avg_steps"], "f2"),
                _fmt(d["avg_step_words"], "f2"), _fmt(d["table_grounding"]), _fmt(d["col_grounding"]),
                ex_qd, ex_qs,
            ])
        L += _box_table(hdr, body, sep_before_last=True)
        lat_qd = _fmt(qd_js["ALL"]["reasoning_latency_s"], "f2") if "ALL" in qd_js else "N/A"
        lat_qs = _fmt(qs_js["ALL"]["reasoning_latency_s"], "f2") if "ALL" in qs_js else "N/A"
        rho = _fmt(ref_js.get("spearman_steps_vs_gold_complexity"))
        L.append(f"  Latensi QD rata-rata: {lat_qd}s (QD) dan {lat_qs}s (QD + SPLADE).")
        L.append(f"  Korelasi Spearman (jumlah langkah vs jumlah tabel+kolom acuan): {rho}.")

    # ---- 2.2 Dampak Parsing & Grounding terhadap EX (Tabel 3) --------------
    L.append("\n  2.2 Dampak Parsing & Grounding terhadap EX (Sumber Tabel 3)")
    qd_rs = rows.get("only_qd", [])
    qs_rs = rows.get("qd_splade", [])

    def _ex_cnt_qd(sub: List[Dict]) -> str:
        if not sub:
            return "N/A"
        hits = sum(1 for r in sub if r["ex"] is True)
        return f"{hits / len(sub) * 100:5.2f}% ({hits}/{len(sub)})"

    qd_ok   = [r for r in qd_rs if r["decomp_parse_ok"]]
    qd_fail = [r for r in qd_rs if r["decomp_parse_ok"] is False]
    qs_ok   = [r for r in qs_rs if r["decomp_parse_ok"]]
    qs_fail = [r for r in qs_rs if r["decomp_parse_ok"] is False]
    qd_hi   = [r for r in qd_rs if (r["gold_col_mention"] or 0) >= 0.5]
    qd_lo   = [r for r in qd_rs if r["gold_col_mention"] is not None and r["gold_col_mention"] < 0.5]
    qs_hi   = [r for r in qs_rs if (r["gold_col_mention"] or 0) >= 0.5]
    qs_lo   = [r for r in qs_rs if r["gold_col_mention"] is not None and r["gold_col_mention"] < 0.5]

    L += _box_table(
        ["Kelompok Pertanyaan", "n", "EX (QD)", "EX (QD + SPLADE)"],
        [
            ["Plan BERHASIL diparsing",         len(qd_ok),   _ex_cnt_qd(qd_ok),   _ex_cnt_qd(qs_ok)],
            ["Plan GAGAL diparsing (fallback)", len(qd_fail), _ex_cnt_qd(qd_fail), _ex_cnt_qd(qs_fail)],
            ["ColGround >= 0.5 (saat parse OK)", len(qd_hi),  _ex_cnt_qd(qd_hi),   _ex_cnt_qd(qs_hi)],
            ["ColGround <  0.5 (saat parse OK)", len(qd_lo),  _ex_cnt_qd(qd_lo),   _ex_cnt_qd(qs_lo)],
        ],
    )

    # ---- 2.3 Overhead QD ---------------------------------------------------
    L.append("\n  2.3 Overhead QD (Latensi & Tambahan Token Prompt)")
    b2 = []
    for m_on, m_off, _ in [QD_PAIRS[1], QD_PAIRS[0]]:
        a, b = rows.get(m_off, []), rows.get(m_on, [])
        if not a or not b:
            continue
        b2.append([
            f"{MODE_DISPLAY[m_on]} vs {MODE_DISPLAY[m_off]}",
            _fmt(_mean(_vals(b, "reasoning_latency_s")), "f2"),
            _fmt(_mean(_vals(b, "total_latency_s")), "f2"),
            _fmt(_mean(_vals(a, "total_latency_s")), "f2"),
            _fmt(_mean([r["prompt_tokens"] for r in b]), "f2"),
            _fmt(_mean([r["prompt_tokens"] for r in a]), "f2"),
        ])
    L += _box_table(
        ["Perbandingan", "QD Lat(s)", "Total QD(s)", "Total Ctrl(s)", "Tok PromptQD", "Tok Ctrl"],
        b2,
    )

    # ---- 2.4 Efek QD terhadap EX (paired) ----------------------------------
    L.append("\n  2.4 Efek QD terhadap EX (Paired McNemar Exact)")
    L += _paired_block(rows, [QD_PAIRS[1], QD_PAIRS[0]], "QD", js, "qd_effect")
    return "\n".join(L), js


# =============================================================================
# Report: Perbandingan SPLADE vs QD (head-to-head)
# =============================================================================

def _load_detail_csv() -> Dict[Tuple[str, int], Dict[str, Any]]:
    """EM / F1 / schema_valid per test dari detail CSV evaluasi (hasil 01_evaluate_all_modes)."""
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    path = RESULTS_DIR / "02_detail_per_query" / "detail_all_modes.csv"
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

    # ---- 3.1 Perbandingan per Metrik x Tingkat Kesulitan -------------------
    L.append("  3.1 Perbandingan 4 Konfigurasi per Tingkat Kesulitan")
    mode_hdr = ["Kesulitan"] + [MODE_DISPLAY[m] for m in DISPLAY_MODE_ORDER]

    for title, fn, kind in [
        ("[EX Rate]", lambda s: _rate([r["ex"] for r in s]), "pct"),
        ("[EM Rate]", lambda s: _rate([r["em"] for r in s]), "pct"),
        ("[Rata-rata Component F1 per Query]", lambda s: _mean(_vals(s, "f1")), "f4"),
    ]:
        L.append(f"\n  {title}")
        body = []
        for diff in _levels():
            cells = [_short_diff(diff)]
            for m in DISPLAY_MODE_ORDER:
                sub = _subset(rows.get(m, []), diff)
                cells.append(_fmt(fn(sub), kind) if sub else "N/A")
            body.append(cells)
        L += _box_table(mode_hdr, body, sep_before_last=True)

    L.append("\n  [Total Latensi Rata-rata (detik) & Token Prompt SQL]")
    lat_body = []
    for diff in _levels():
        cells = [_short_diff(diff)]
        for m in DISPLAY_MODE_ORDER:
            sub = _subset(rows.get(m, []), diff)
            if sub:
                lat_s = _mean(_vals(sub, "total_latency_s"))
                tok_s = _mean([r["prompt_tokens"] for r in sub])
                cells.append(f"{lat_s:6.2f}s | {tok_s:5.1f} tok" if lat_s is not None else "N/A")
            else:
                cells.append("N/A")
        lat_body.append(cells)
    L += _box_table(mode_hdr, lat_body, sep_before_last=True)

    # ---- 3.2 Kontribusi vs baseline + sinergi ------------------------------
    L.append("\n  3.2 Kontribusi terhadap Baseline & Sinergi (Delta EX, poin persentase)")
    body = []
    for diff in _levels():
        def ex(m):
            s = _subset(rows.get(m, []), diff)
            return _rate([r["ex"] for r in s]) if s else None
        b, s_, q_, f_ = ex("baseline"), ex("only_splade"), ex("only_qd"), ex("qd_splade")
        if None in (b, s_, q_, f_):
            continue
        ds, dq, df = (s_ - b) * 100, (q_ - b) * 100, (f_ - b) * 100
        syn = df - (ds + dq)
        if abs(syn) < 1e-9:
            syn = 0.0
        body.append([_short_diff(diff), f"{ds:+.2f}", f"{dq:+.2f}", f"{df:+.2f}",
                     f"{ds + dq:+.2f}", f"{syn:+.2f}"])
        js.setdefault("contribution", {})[_lbl(diff)] = {
            "splade_pp": ds, "qd_pp": dq, "full_pp": df, "synergy_pp": syn}
    L += _box_table(["Kesulitan", "SPLADE", "QD", "QD+SPLADE", "Aditif (S+Q)", "Sinergi"], body, sep_before_last=True)

    # ---- 3.3 Head-to-head SPLADE vs QD + Komplementaritas ------------------
    L.append("\n  3.3 Head-to-Head SPLADE vs QD (Paired McNemar, EX) & Komplementaritas")
    body = []
    for diff in _levels():
        a, b = _ex_map(rows.get("only_qd", []), diff), _ex_map(rows.get("only_splade", []), diff)
        if not a or not b:
            continue
        n11, n10, n01, n00, p = _mcnemar(a, b)
        ea, eb = sum(a.values()) / len(a), sum(b.values()) / len(b)
        body.append([_short_diff(diff), _fmt(eb, "pct"), _fmt(ea, "pct"), f"{(eb - ea) * 100:+.2f}pp",
                     n01, n10, f"{p:.4f}"])
        js.setdefault("head_to_head", {})[_lbl(diff)] = {
            "ex_splade": eb, "ex_qd": ea, "splade_only_correct": n01,
            "qd_only_correct": n10, "p_value": p}
    L += _box_table(["Kesulitan", "SPLADE", "QD", "Delta", "SPLADE saja", "QD saja", "p-value"], body, sep_before_last=True)

    ids = sorted(set(_ex_map(rows.get("only_splade", []))) & set(_ex_map(rows.get("only_qd", [])))
                 & set(_ex_map(rows.get("baseline", []))))
    s_map, q_map, b_map = (_ex_map(rows[m]) for m in ("only_splade", "only_qd", "baseline"))
    f_map = _ex_map(rows.get("qd_splade", []))
    cats = {
        "Benar di SPLADE dan QD (keduanya)": sum(1 for i in ids if s_map[i] and q_map[i]),
        "Benar hanya di SPLADE": sum(1 for i in ids if s_map[i] and not q_map[i]),
        "Benar hanya di QD": sum(1 for i in ids if q_map[i] and not s_map[i]),
        "Salah di SPLADE maupun QD": sum(1 for i in ids if not s_map[i] and not q_map[i]),
        "Salah di Baseline, tetapi benar di SPLADE ATAU QD": sum(
            1 for i in ids if not b_map[i] and (s_map[i] or q_map[i])),
        "  ...dan juga benar di QD + SPLADE": sum(
            1 for i in ids if not b_map[i] and (s_map[i] or q_map[i]) and f_map.get(i)),
        "Oracle (benar di minimal 1 dari 4 konfigurasi)": sum(
            1 for i in ids if s_map[i] or q_map[i] or b_map[i] or f_map.get(i)),
    }
    L.append("\n  Ringkasan Komplementaritas (N = 100 pertanyaan):")
    for k, v in cats.items():
        L.append(f"    - {k:<54} : {v:>3} soal")
    js["complementarity"] = cats
    return "\n".join(L), js


def _build_executive_summary(rows: Dict[str, List[Dict]]) -> str:
    """Bangun bagian [0] Ringkasan Eksekutif di bagian paling atas laporan."""
    L: List[str] = []
    L.append("  A. Performa Keseluruhan 4 Konfigurasi (N = 100 pertanyaan)")
    body_a = []
    for m in DISPLAY_MODE_ORDER:
        rs = rows.get(m, [])
        if not rs:
            continue
        body_a.append([
            MODE_DISPLAY[m],
            _fmt(_rate([r["ex"] for r in rs]), "pct"),
            _fmt(_rate([r.get("em") for r in rs]), "pct"),
            _fmt(_mean(_vals(rs, "f1")), "f4"),
            _fmt(_mean(_vals(rs, "total_latency_s")), "f2"),
            _fmt(_mean([r["prompt_tokens"] for r in rs]), "f2"),
        ])
    L += _box_table(["Konfigurasi", "EX Rate", "EM Rate", "Mean F1/Q", "Latensi(s)", "Prompt Tok."], body_a)

    sp, qd = rows.get("only_splade", []), rows.get("only_qd", [])
    sp_ok = [r for r in sp if r["col_full_hit"]]
    sp_no = [r for r in sp if r["col_full_hit"] is False]
    qd_ok = [r for r in qd if r["decomp_parse_ok"]]
    qd_no = [r for r in qd if r["decomp_parse_ok"] is False]
    L.append("\n  B. Perbandingan Inti Tahap SPLADE vs QD")
    body_b = [
        ["Kualitas tahap (utama)",     f"ColRecall = {_fmt(_mean(_vals(sp, 'col_recall')))}",
         f"ParseRate = {_fmt(_rate([r['decomp_parse_ok'] for r in qd]), 'pct')}"],
        ["Kualitas tahap (pendukung)", f"TblRecall = {_fmt(_mean(_vals(sp, 'table_recall')))}",
         f"ColGround = {_fmt(_mean(_vals(qd, 'gold_col_mention')))}"],
        ["Full Hit / Plan Valid",      f"Kolom {_fmt(_rate([r['col_full_hit'] for r in sp]), 'pct')} | Tabel {_fmt(_rate([r['table_full_hit'] for r in sp]), 'pct')}",
         f"{len(qd_ok)}/{len(qd)} plan valid"],
        ["Latensi tahap saja (s)",     f"{_fmt(_mean(_vals(sp, 'splade_latency_s')), 'f2')} detik",
         f"{_fmt(_mean(_vals(qd, 'reasoning_latency_s')), 'f2')} detik"],
        ["Total latensi pipeline (s)", f"{_fmt(_mean(_vals(sp, 'total_latency_s')), 'f2')} detik",
         f"{_fmt(_mean(_vals(qd, 'total_latency_s')), 'f2')} detik"],
        ["EX keseluruhan",             _fmt(_rate([r["ex"] for r in sp]), "pct"),
         _fmt(_rate([r["ex"] for r in qd]), "pct")],
        ["EX saat tahap SUKSES",
         f"{_fmt(_rate([r['ex'] for r in sp_ok]), 'pct')} ({sum(1 for r in sp_ok if r['ex'])}/{len(sp_ok)} lengkap)",
         f"{_fmt(_rate([r['ex'] for r in qd_ok]), 'pct')} ({sum(1 for r in qd_ok if r['ex'])}/{len(qd_ok)} parse OK)"],
        ["EX saat tahap GAGAL",
         f"{_fmt(_rate([r['ex'] for r in sp_no]), 'pct')} ({sum(1 for r in sp_no if r['ex'])}/{len(sp_no)} terlewat)",
         f"{_fmt(_rate([r['ex'] for r in qd_no]), 'pct')} ({sum(1 for r in qd_no if r['ex'])}/{len(qd_no)} parse fail)"],
    ]
    L += _box_table(["Aspek", "SPLADE (only_splade)", "QD (only_qd)"], body_b, alignments=["<", "<", "<"])
    return "\n".join(L)


def _glossary_text() -> str:
    return (
        "  ColRec / TblRec  : Proporsi kolom/tabel acuan yang masuk ke top-10 SPLADE\n"
        "                     (di-resolve terhadap skema db.sql).\n"
        "  ColPrec          : Proporsi kolom kandidat yang benar-benar dipakai Gold SQL.\n"
        "  ColFullHit       : % pertanyaan dengan SELURUH kolom acuan terambil (ketat).\n"
        "  TblFullHit       : % pertanyaan dengan SELURUH tabel acuan terambil.\n"
        "  LegacyRc         : Metrik recall lama (hanya kolom ber-prefix tabel).\n"
        "  ParseRate        : % keluaran QD yang berhasil diparsing menjadi langkah valid.\n"
        "  TblGrnd/ColGrnd  : Proksi leksikal fraksi tabel/kolom acuan pada teks langkah QD.\n"
        "  Perbaikan/Regresi: Jumlah soal membaik (kontrol salah -> metode benar) atau\n"
        "                     menurun (kontrol benar -> metode salah).\n"
        "  Sinergi          : Selisih Delta(QD+SPLADE) - Aditif(SPLADE + QD).\n"
        "                     Positif = saling melengkapi; negatif = saling mengganggu."
    )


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
    exec_sum = _build_executive_summary(rows)
    bar = "=" * 80
    toc = (
        "DAFTAR ISI\n"
        "  [0] Ringkasan Eksekutif (Angka Utama untuk Tabel 2, 3, 4, dan 5)\n"
        "  [1] Analisis Tahap SPLADE Retrieval\n"
        "  [2] Analisis Tahap Query Decomposition (QD)\n"
        "  [3] Perbandingan Langsung 4 Konfigurasi & Sinergi\n"
        "  [4] Kamus Singkat Metrik\n"
    )
    report = "\n".join([
        bar, "  LAPORAN ANALISIS PER-TAHAP: SPLADE RETRIEVAL & QUERY DECOMPOSITION (QD)", bar, "",
        toc,
        bar, "  [0] RINGKASAN EKSEKUTIF", bar, "", exec_sum, "",
        bar, "  [1] ANALISIS TAHAP SPLADE RETRIEVAL", bar, "", s_txt, "",
        bar, "  [2] ANALISIS TAHAP QUERY DECOMPOSITION (QD)", bar, "", q_txt, "",
        bar, "  [3] PERBANDINGAN LANGSUNG 4 KONFIGURASI & SINERGI", bar, "", c_txt, "",
        bar, "  [4] KAMUS SINGKAT METRIK", bar, _glossary_text(), bar, "",
    ])
    (OUT_DIR / "stage_analysis_report.txt").write_text(report, encoding="utf-8")
    (OUT_DIR / "stage_analysis_summary.json").write_text(
        json.dumps(js, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_detail_csv(OUT_DIR / "stage_analysis_per_query.csv", rows)
    print(f"[Done] {OUT_DIR / 'stage_analysis_report.txt'}")


if __name__ == "__main__":
    main()
