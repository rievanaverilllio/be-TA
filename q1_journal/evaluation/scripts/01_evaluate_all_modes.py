# -*- coding: utf-8 -*-
"""
evaluasi_q1.py
--------------
Evaluator Q1 Journal — analisis menyeluruh dari output JSONL pipeline Text2SQL.

Membaca satu atau lebih file JSONL (output test_growntruth_type.py) lalu menghasilkan:

  1.  Teks Report   (.txt)  — laporan naratif lengkap, persis seperti evaluasi_growntruth_type.txt
                              tapi jauh lebih rinci dengan section tambahan untuk jurnal Q1
  2.  CSV Detail    (.csv)  — satu baris per (test_id × mode): semua metrik, siap buka di Excel
  3.  CSV Summary   (*_summary.csv) — pivot tabel per mode × per difficulty
  4.  JSON Summary  (.json) — semua metrik agregat dalam bentuk machine-readable

Metrik yang dihitung:
  ● Execution Accuracy (EX) — via PostgreSQL
  ● Component Matching (P / R / F1) — breakdown per komponen SQL
      (TABLE, SEL, JOINON, WHERE, GROUP, ORDER, LIMIT)
  ● Schema Validity
  ● Ablation Comparison — tabel perbandingan langsung semua mode dalam satu run
  ● Error Analysis — distribusi kegagalan per jenis violation
  ● Latency stats (dari field runtime_s di JSONL)
  ● Partial Match Accuracy (EM-like but flexible)

Usage:
  # Evaluasi semua 4 mode sekaligus (rekomendasi untuk jurnal Q1):
  python evaluasi_q1.py --all-modes

  # Evaluasi satu mode:
  python evaluasi_q1.py --in test-growntruth/output/test_growntruth_type_qd_splade.txt

  # Dengan koneksi PostgreSQL (untuk EX):
  python evaluasi_q1.py --all-modes --pg-host localhost --pg-user postgres --pg-password 4umarbinabdulaziz --pg-database llm_text_to_sql

  # Pakai default credentials (sama dengan api_server.py):
  python evaluasi_q1.py --all-modes --use-default-pg
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Force UTF-8 stdout on Windows to avoid UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    import numpy as np
    from statsmodels.stats.contingency_tables import mcnemar
except ImportError:
    np = None
    mcnemar = None

def _ascii_box_table(
    headers: List[str],
    rows_data: List[List[Any]],
    alignments: Optional[List[str]] = None,
) -> str:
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
        return "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def _fmt_row(cells: List[str]) -> str:
        parts = []
        for i, (c, w) in enumerate(zip(cells, widths)):
            al = alignments[i] if i < len(alignments) else "<"
            parts.append(f" {c:{al}{w}} ")
        return "|" + "|".join(parts) + "|"

    out = [_hline(), _fmt_row([str(h) for h in headers]), _hline()]
    for r in str_rows:
        out.append(_fmt_row(r))
    out.append(_hline())
    return "\n".join(out)


def _mcnemar_exact_and_midp(b: int, c: int) -> Tuple[float, float]:
    """Hitung p-value McNemar dua sisi eksak kondisional dan mid-p (tanpa ketergantungan statsmodels)."""
    import math as _m
    n = b + c
    if n == 0:
        return 1.0, 1.0
    k = min(b, c)
    tail = sum(_m.comb(n, i) for i in range(k + 1)) / (2 ** n)
    p_exact = min(1.0, 2.0 * tail)
    p_mid = min(1.0, p_exact - (_m.comb(n, k) / (2 ** n)))
    return p_exact, p_mid


def write_statistical_analysis(results_by_mode: Dict[str, List['TestResult']], out_dir: Path, timestamp: str):
    """
    Menghitung uji signifikansi statistik (McNemar eksak & mid-p untuk seluruh 6 pasangan EX,
    serta Median/IQR/P95 untuk Latency) dalam format tabel berkotak yang mudah dibaca.
    """
    mode_names = {
        "baseline":    "Baseline",
        "only_splade": "SPLADE",
        "only_qd":     "QD",
        "qd_splade":   "QD + SPLADE",
    }
    mode_order = [m for m in ["baseline", "only_splade", "only_qd", "qd_splade"] if m in results_by_mode]
    if len(mode_order) < 2:
        print("[WARN] Minimal 2 mode diperlukan untuk analisis statistik.")
        return

    pairs = [
        ("only_splade", "baseline"),
        ("only_qd",     "baseline"),
        ("qd_splade",   "baseline"),
        ("qd_splade",   "only_splade"),
        ("qd_splade",   "only_qd"),
        ("only_splade", "only_qd"),
    ]

    summary_dir = out_dir / "01_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    out_file = summary_dir / "statistical_mcnemar_latency.txt"

    mcnemar_rows = []
    detail_blocks = []
    for key_a, key_b in pairs:
        if key_a not in results_by_mode or key_b not in results_by_mode:
            continue
        name_a, name_b = mode_names[key_a], mode_names[key_b]
        res_a = {r.test_id: r for r in results_by_mode[key_a]}
        res_b = {r.test_id: r for r in results_by_mode[key_b]}
        c_ids = {
            tid for tid in set(res_a).intersection(res_b)
            if res_a[tid].execution_match is not None and res_b[tid].execution_match is not None
        }
        if not c_ids:
            continue
        n11 = sum(1 for tid in c_ids if res_a[tid].execution_match is True  and res_b[tid].execution_match is True)
        n10 = sum(1 for tid in c_ids if res_a[tid].execution_match is True  and res_b[tid].execution_match is False)
        n01 = sum(1 for tid in c_ids if res_a[tid].execution_match is False and res_b[tid].execution_match is True)
        n00 = sum(1 for tid in c_ids if res_a[tid].execution_match is False and res_b[tid].execution_match is False)
        ex_a = (n11 + n10) / len(c_ids) * 100.0
        ex_b = (n11 + n01) / len(c_ids) * 100.0
        delta_pp = ex_a - ex_b
        p_exact, p_mid = _mcnemar_exact_and_midp(n10, n01)
        sig = "Signifikan" if p_exact < 0.05 else "Tidak signifikan"
        mcnemar_rows.append([
            f"{name_a} vs {name_b}",
            n10, n01, f"{delta_pp:+.0f} pp", f"{p_exact:.4f}", f"{p_mid:.4f}", sig,
        ])
        detail_blocks.append(
            f"  [{name_a} vs {name_b}]  (N = {len(c_ids)})\n"
            f"    Sama-sama Benar : {n11:>3} | Sama-sama Salah : {n00:>3}\n"
            f"    Hanya {name_a:<11} benar : {n10:>3} | Hanya {name_b:<11} benar : {n01:>3}\n"
            f"    Delta EX : {delta_pp:+.2f} pp | p-exact = {p_exact:.4f} | p-mid = {p_mid:.4f} -> {sig}\n"
        )

    lat_rows = []
    for mode in mode_order:
        lats = sorted(r.runtime_s for r in results_by_mode[mode] if r.runtime_s is not None)
        if lats:
            if np is not None:
                mean_v = float(np.mean(lats))
                med_v = float(np.median(lats))
                q1, q3 = [float(x) for x in np.percentile(lats, [25, 75])]
                p95_v = float(np.percentile(lats, 95))
            else:
                mean_v = sum(lats) / len(lats)
                mid = len(lats) // 2
                med_v = lats[mid] if len(lats) % 2 else (lats[mid - 1] + lats[mid]) / 2
                q1 = lats[len(lats) // 4]
                q3 = lats[(3 * len(lats)) // 4]
                p95_v = lats[min(len(lats) - 1, int(round(0.95 * (len(lats) - 1))))]
            lat_rows.append([
                mode_names[mode], f"{mean_v:.2f}", f"{med_v:.2f}", f"{q3 - q1:.2f}", f"{p95_v:.2f}"
            ])
        else:
            lat_rows.append([mode_names[mode], "N/A", "N/A", "N/A", "N/A"])

    bar = "=" * 80
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(f"{bar}\n")
        f.write("  ANALISIS UJI STATISTIK SIGNIFIKANSI (McNEMAR) & DISTRIBUSI LATENSI\n")
        f.write(f"{bar}\n")
        f.write(f"  Dibuat : {timestamp} | Alpha = 0.05 (dua sisi)\n\n")

        f.write("1. RINGKASAN UJI McNEMAR BERPASANGAN — EXECUTION ACCURACY (Sumber Tabel 5)\n")
        f.write("   A dan B mengikuti urutan pada kolom Perbandingan; Delta EX = EX(A) - EX(B).\n\n")
        f.write(_ascii_box_table(
            ["Perbandingan (A vs B)", "Hanya A", "Hanya B", "Delta EX", "p-exact", "p-mid", "Status (a=0.05)"],
            mcnemar_rows,
            alignments=["<", ">", ">", ">", ">", ">", "<"],
        ) + "\n\n")

        f.write("2. RINCIAN KONTINGENSI PER PASANGAN\n")
        f.write("-" * 80 + "\n")
        for blk in detail_blocks:
            f.write(blk + "\n")

        f.write("3. DISTRIBUSI WAKTU INFERENSI TOTAL PER KONFIGURASI (detik)\n\n")
        f.write(_ascii_box_table(
            ["Konfigurasi", "Mean (s)", "Median (s)", "IQR (s)", "P95 (s)"],
            lat_rows,
        ) + "\n")

    print(f"[OUT] Statistical Analysis -> 01_summary/{out_file.name}")

# =============================================================================
# Paths
# =============================================================================
SCRIPT_DIR      = Path(__file__).resolve().parent
EVAL_DIR        = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("script", "scripts") else SCRIPT_DIR
PROJECT_ROOT    = EVAL_DIR.parent.parent
Q1_RESULTS_DIR  = PROJECT_ROOT / "q1_journal" / "inference" / "q1_results"          # ← output dari q1_evaluator.py
GROUNDTRUTH_DIR = PROJECT_ROOT / "test-growntruth" / "growntruth"
BREAKDOWN_DIR   = PROJECT_ROOT / "test-growntruth" / "breakdown"
DB_SQL_PATH     = PROJECT_ROOT / "database" / "db.sql"

# Default JSONL input files per mode
# Struktur: q1_results/{mode}/test_growntruth_type_{mode}.jsonl
MODE_JSONL: Dict[str, Path] = {
    "qd_splade":  Q1_RESULTS_DIR / "qd_splade"  / "test_growntruth_type_qd_splade.jsonl",
    "only_qd":    Q1_RESULTS_DIR / "only_qd"    / "test_growntruth_type_only_qd.jsonl",
    "only_splade": Q1_RESULTS_DIR / "only_splade" / "test_growntruth_type_only_splade.jsonl",
    "baseline":    Q1_RESULTS_DIR / "baseline"    / "test_growntruth_type_baseline.jsonl",
}
MODE_ORDER = ["qd_splade", "only_splade", "only_qd", "baseline"]

# Modes that use CoT reasoning (have actual join_needed_pred / nested_needed_pred predictions)
MODES_WITH_COT = {"qd_splade", "only_qd"}
# Modes that use SPLADE retrieval (limited candidate schema instead of full schema)
MODES_WITH_SPLADE = {"qd_splade", "only_splade"}

# Default PostgreSQL credentials (same as api_server.py)
DEFAULT_PG = {
    "host":     "localhost",
    "port":     5432,
    "user":     "postgres",
    "password": "4umarbinabdulaziz",
    "database": "llm_text_to_sql",
    "schema":   "public",
}

COMPONENT_PREFIXES = ["TABLE", "SEL", "JOINON", "WHERE", "GROUP", "ORDER", "LIMIT"]

# =============================================================================
# Schema loader (from db.sql)
# =============================================================================
_DB_SCHEMA_CACHE: Optional[Dict[str, Set[str]]] = None


def _load_db_schema(db_sql_path: Path = DB_SQL_PATH) -> Dict[str, Set[str]]:
    """Load database schema (table -> set of columns) from db.sql using SQLGlot DDL AST parser."""
    global _DB_SCHEMA_CACHE
    if _DB_SCHEMA_CACHE is not None:
        return _DB_SCHEMA_CACHE

    if not db_sql_path.exists():
        _DB_SCHEMA_CACHE = {}
        return _DB_SCHEMA_CACHE

    from sqlglot import exp, parse

    text = db_sql_path.read_text(encoding="utf-8", errors="ignore")
    create_blocks = re.findall(r"CREATE\s+TABLE\s+.*?;", text, flags=re.IGNORECASE | re.DOTALL)
    ddl_sql = "\n".join(create_blocks)

    schema: Dict[str, Set[str]] = {}
    for ast in parse(ddl_sql, read="mysql"):
        if isinstance(ast, exp.Create) and isinstance(ast.this, exp.Schema):
            tbl_node = ast.this.this
            tname = (tbl_node.name if isinstance(tbl_node, exp.Table) else str(tbl_node)).lower()
            cols = {
                col_def.name.lower()
                for col_def in ast.this.expressions
                if isinstance(col_def, exp.ColumnDef) and col_def.name
            }
            if tname:
                schema[tname] = cols

    _DB_SCHEMA_CACHE = schema
    return schema


# =============================================================================
# SQL utilities & SQLGlot AST helpers
# =============================================================================

def _safe_lower(s: str) -> str:
    return (s or "").lower()

def _normalize(sql: str) -> str:
    sql = (sql or "").replace("`", "")
    return re.sub(r"\s+", " ", sql).strip()

def _clean_sql(sql_text: str) -> str:
    sql_text = (sql_text or "").strip().strip("`")
    lines = [line.strip() for line in sql_text.splitlines() if line.strip()]
    statement: List[str] = []
    in_stmt = False
    for line in lines:
        if not in_stmt and line.lower().startswith("select"):
            in_stmt = True
        if in_stmt:
            if line.startswith("```"):
                break
            statement.append(line)
            if line.endswith(";"):
                break
    cleaned = " ".join(statement).strip() if statement else sql_text
    if not cleaned:
        return ""
    if ";" in cleaned:
        cleaned = cleaned.split(";", 1)[0].strip() + ";"
    elif not cleaned.endswith(";"):
        cleaned += ";"
    return cleaned

def _strip_semi(sql: str) -> str:
    s = (sql or "").strip()
    return s[:-1] if s.endswith(";") else s


def _parse_sqlglot_tolerant(sql_for_parse: str):
    """Parse SQL into a sqlglot AST (MySQL dialect), tolerating truncated trailing fragments."""
    import sqlglot

    s = (sql_for_parse or "").strip().rstrip(";").replace("\\'", "''")
    if not s:
        return None
    try:
        return sqlglot.parse_one(s, read="mysql")
    except Exception:
        pass
    repaired = re.sub(
        r"\s+(?:(?:inner|left|right|full|cross)\s+)?join\s*\(\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    repaired = re.sub(r"\s+union(?:\s+all)?\s*$", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s+where\s+[^()]*\bin\s*\(\s*$", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s+where\s+[^()]*=\s*\(\s*$", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s+from\s*\(\s*$", "", repaired, flags=re.IGNORECASE)
    if repaired != s:
        try:
            return sqlglot.parse_one(repaired, read="mysql")
        except Exception:
            pass
    return None


def _parse_sql_ast(sql: str):
    cleaned = _normalize(_clean_sql(sql))
    if not cleaned:
        return None
    return _parse_sqlglot_tolerant(cleaned)


def _has_order_by(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    return bool(ast is not None and ast.find(exp.Order) is not None)


def _is_join_query(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    if ast is None:
        return False
    if ast.find(exp.Join) is not None:
        return True
    for sel in ast.find_all(exp.Select):
        from_node = sel.args.get("from_") or sel.args.get("from")
        if from_node is not None and from_node.expressions:
            return True
    return False


def _has_subquery(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    if ast is None:
        return False
    return len(list(ast.find_all(exp.Select))) > 1 or ast.find(exp.Subquery) is not None


def _has_aggregation(sql: str) -> bool:
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    if ast is None:
        return False
    return ast.find(exp.Group) is not None or ast.find(exp.Having) is not None


def _question_requires_order_by(q: str) -> bool:
    q = _safe_lower(q)
    return any(c in q for c in [
        "order by", "sort", "sorted", "ascending", "descending",
        "highest", "lowest", "top ", "bottom ", "latest", "newest",
        "oldest", "most ", "least ", "rank",
    ])


def _extract_tables_and_aliases(sql: str) -> Tuple[Set[str], Dict[str, str]]:
    """Extract referenced base tables and table alias map using SQLGlot AST."""
    from sqlglot import exp
    ast = _parse_sql_ast(sql)
    if ast is None:
        return set(), {}
    tables: Set[str] = set()
    alias_map: Dict[str, str] = {}
    cte_names = {c.alias_or_name.lower() for c in ast.find_all(exp.CTE) if c.alias_or_name}
    for tbl in ast.find_all(exp.Table):
        tname = (tbl.name or "").lower()
        if not tname or tname in cte_names:
            continue
        tables.add(tname)
        if tbl.alias and tbl.alias.lower() != tname:
            alias_map[tbl.alias.lower()] = tname
    return tables, alias_map


# =============================================================================
# SQLGlot AST Component Extractor & Canonicalizer
# =============================================================================

def _flatten_bool_ast(node) -> List[Any]:
    from sqlglot import exp
    if isinstance(node, exp.Paren):
        return _flatten_bool_ast(node.this)
    if isinstance(node, (exp.And, exp.Or)):
        return _flatten_bool_ast(node.left) + _flatten_bool_ast(node.right)
    return [node]


def _scope_tables_for_select(sel, all_tables: List[str]) -> List[str]:
    from sqlglot import exp
    tbls: List[str] = []
    from_node = sel.args.get("from_") or sel.args.get("from")
    if from_node is not None and isinstance(from_node.this, exp.Table) and from_node.this.name:
        tbls.append(from_node.this.name.lower())
    for jn in (sel.args.get("joins") or []):
        if isinstance(jn.this, exp.Table) and jn.this.name:
            tbls.append(jn.this.name.lower())
    return tbls if tbls else all_tables


def _resolve_ast_columns(
    node,
    alias_map: Dict[str, str],
    default_tables: List[str],
    all_tables: List[str],
    db_schema: Dict[str, Set[str]],
):
    from sqlglot import exp

    def _transform(n):
        if isinstance(n, exp.Column):
            col_name = n.name.lower()
            tbl_name = n.table.lower() if n.table else ""
            real_tbl = alias_map.get(tbl_name, tbl_name)
            if not real_tbl:
                enc_sel = n.find_ancestor(exp.Select)
                scope_tbls = _scope_tables_for_select(enc_sel, default_tables) if enc_sel else default_tables
                owners = [t for t in scope_tbls if col_name in db_schema.get(t, set())]
                if not owners:
                    owners = [t for t in all_tables if col_name in db_schema.get(t, set())]
                if len(owners) == 1:
                    real_tbl = owners[0]
                elif len(scope_tbls) == 1:
                    real_tbl = scope_tbls[0]
            if real_tbl:
                return exp.column(col_name, table=real_tbl)
            return exp.column(col_name)
        if isinstance(n, exp.Table):
            tname = n.name.lower()
            return exp.table_(tname)
        return n

    return node.copy().transform(_transform)


def _canonicalize_ast_expr(
    node,
    alias_map: Dict[str, str],
    col_alias_map: Dict[str, Any],
    default_tables: List[str],
    all_tables: List[str],
    db_schema: Dict[str, Set[str]],
    expand_col_alias: bool = False,
) -> str:
    from sqlglot import exp
    expr = node.copy()
    while isinstance(expr, exp.Paren):
        expr = expr.this

    if expand_col_alias and col_alias_map:
        def _expand_alias(n):
            if isinstance(n, exp.Column) and not n.table:
                cname = n.name.lower()
                if cname in col_alias_map:
                    return col_alias_map[cname].copy()
            return n
        expr = expr.transform(_expand_alias)

    expr = _resolve_ast_columns(expr, alias_map, default_tables, all_tables, db_schema)

    def _canon_eq(n):
        if isinstance(n, exp.EQ):
            l_sql = re.sub(r"\s+", " ", n.left.sql(dialect="mysql").strip()).lower()
            r_sql = re.sub(r"\s+", " ", n.right.sql(dialect="mysql").strip()).lower()
            if l_sql > r_sql:
                return exp.EQ(this=n.right, expression=n.left)
        return n

    expr = expr.transform(_canon_eq)
    s = expr.sql(dialect="mysql").strip()
    return re.sub(r"\s+", " ", s).lower()


def extract_components(sql: str, *, ignore_order_by: bool = False) -> Set[str]:
    """
    Extract canonicalized SQL clause components exclusively using SQLGlot AST parsing:
      - Lowercases all identifiers and SQL keywords
      - Resolves table aliases (e.g., e.emp_id -> employee_data.emp_id)
      - Qualifies unqualified columns to <table.col> using scope + DB schema
      - Expands SELECT column aliases in WHERE, GROUP BY, HAVING, and ORDER BY
      - Splits WHERE / HAVING / JOIN ON conjunctions via AST (preserving subqueries & BETWEEN)
      - Canonicalizes commutative equality (a = b <-> b = a)
      - Strips ASC/DESC direction in ORDER BY when order direction is not evaluated
    """
    from sqlglot import exp

    ast = _parse_sql_ast(sql)
    if ast is None:
        return set()

    if not isinstance(ast, exp.Select):
        sel_node = ast.find(exp.Select)
        if sel_node is None:
            return set()
        ast = sel_node

    db_schema = _load_db_schema()
    components: Set[str] = set()

    alias_map: Dict[str, str] = {}
    distinct_tables: List[str] = []
    seen_t: Set[str] = set()
    for tbl in ast.find_all(exp.Table):
        tname = (tbl.name or "").lower()
        if not tname:
            continue
        components.add(f"TABLE:{tname}")
        if tname not in seen_t:
            distinct_tables.append(tname)
            seen_t.add(tname)
        if tbl.alias and tbl.alias.lower() != tname:
            alias_map[tbl.alias.lower()] = tname

    active_tables = _scope_tables_for_select(ast, distinct_tables)

    # SELECT expressions + column aliases
    col_alias_map: Dict[str, Any] = {}
    is_distinct = bool(ast.args.get("distinct"))
    for idx, sel_expr in enumerate(ast.expressions):
        target = sel_expr
        if isinstance(sel_expr, exp.Alias):
            alias_name = sel_expr.alias.lower()
            target = sel_expr.this
            col_alias_map[alias_name] = _resolve_ast_columns(
                target, alias_map, active_tables, distinct_tables, db_schema
            )
        c_str = _canonicalize_ast_expr(
            target, alias_map, col_alias_map, active_tables, distinct_tables, db_schema, expand_col_alias=False
        )
        if c_str:
            if is_distinct and idx == 0 and not c_str.startswith("distinct "):
                c_str = f"distinct {c_str}"
            components.add(f"SEL:{c_str}")

    # JOIN ON
    for join_node in ast.find_all(exp.Join):
        on_expr = join_node.args.get("on")
        if on_expr is not None:
            for cond in _flatten_bool_ast(on_expr):
                c_str = _canonicalize_ast_expr(
                    cond, alias_map, col_alias_map, distinct_tables, distinct_tables, db_schema, expand_col_alias=False
                )
                if c_str:
                    components.add(f"JOINON:{c_str}")

    # WHERE
    where_node = ast.args.get("where")
    if where_node is not None and where_node.this is not None:
        for atom in _flatten_bool_ast(where_node.this):
            c_str = _canonicalize_ast_expr(
                atom, alias_map, col_alias_map, active_tables, distinct_tables, db_schema, expand_col_alias=True
            )
            if c_str:
                components.add(f"WHERE:{c_str}")

    # GROUP BY (+ HAVING)
    group_node = ast.args.get("group")
    having_node = ast.args.get("having")
    if group_node is not None:
        for g_expr in (group_node.expressions or []):
            c_str = _canonicalize_ast_expr(
                g_expr, alias_map, col_alias_map, active_tables, distinct_tables, db_schema, expand_col_alias=True
            )
            if c_str:
                components.add(f"GROUP:{c_str}")
    if having_node is not None and having_node.this is not None:
        for h_atom in _flatten_bool_ast(having_node.this):
            c_str = _canonicalize_ast_expr(
                h_atom, alias_map, col_alias_map, active_tables, distinct_tables, db_schema, expand_col_alias=True
            )
            if c_str:
                components.add(f"GROUP:having {c_str}")

    # ORDER BY
    order_node = ast.args.get("order")
    if order_node is not None and not ignore_order_by:
        for o_expr in (order_node.expressions or []):
            target = o_expr.this if isinstance(o_expr, exp.Ordered) else o_expr
            c_str = _canonicalize_ast_expr(
                target, alias_map, col_alias_map, active_tables, distinct_tables, db_schema, expand_col_alias=True
            )
            if c_str:
                components.add(f"ORDER:{c_str}")

    # LIMIT
    limit_node = ast.args.get("limit")
    if limit_node is not None and limit_node.expression is not None:
        lim_str = limit_node.expression.sql().strip()
        if lim_str.isdigit():
            components.add(f"LIMIT:{lim_str}")

    return components


# =============================================================================
# Schema Validation (SQLGlot AST)
# =============================================================================

def validate_sql_schema(sql: str, schema: Dict[str, Set[str]]) -> Tuple[bool, List[str]]:
    """Validate referenced tables and columns against DB schema exclusively using SQLGlot AST."""
    from sqlglot import exp

    if not (sql or "").strip():
        return False, ["Empty SQL"]
    cleaned = _normalize(_clean_sql(sql))
    if not cleaned:
        return False, ["Empty SQL"]

    ast = _parse_sqlglot_tolerant(cleaned)
    if ast is None:
        return False, ["Unparseable SQL"]

    violations: List[str] = []
    if "?" in cleaned or list(ast.find_all(exp.Placeholder)):
        violations.append("Parameterized SQL (found '?')")

    cte_names = {c.alias_or_name.lower() for c in ast.find_all(exp.CTE) if c.alias_or_name}
    subq_aliases = {s.alias.lower() for s in ast.find_all(exp.Subquery) if s.alias}
    col_aliases = {a.alias.lower() for a in ast.find_all(exp.Alias) if a.alias}

    ref_tables: Set[str] = set()
    alias_map: Dict[str, str] = {}
    for t in ast.find_all(exp.Table):
        tn = (t.name or "").lower()
        if not tn or tn in cte_names:
            continue
        ref_tables.add(tn)
        if t.alias and t.alias.lower() != tn:
            alias_map[t.alias.lower()] = tn

    if ref_tables:
        bad = sorted(t for t in ref_tables if t not in schema)
        if bad:
            violations.append("Unknown tables: " + ", ".join(bad))

    unknown_q: List[str] = []
    unknown_u: List[str] = []
    union_cols: Set[str] = set()
    for t in ref_tables:
        union_cols |= schema.get(t, set())

    for col in ast.find_all(exp.Column):
        cn = (col.name or "").lower()
        tn = (col.table or "").lower()
        if not cn or cn == "*":
            continue
        if tn:
            if tn in subq_aliases or tn in cte_names:
                continue
            rt = alias_map.get(tn, tn)
            if rt in schema:
                if cn not in schema.get(rt, set()):
                    unknown_q.append(f"{rt}.{cn}")
            elif rt in ref_tables:
                unknown_q.append(f"{rt}.{cn}")
        else:
            if cn in col_aliases or cn in cte_names or cn in subq_aliases or cn in ref_tables or cn in alias_map:
                continue
            if union_cols and cn not in union_cols:
                unknown_u.append(cn)

    if unknown_q:
        violations.append("Unknown qualified columns: " + ", ".join(dict.fromkeys(unknown_q)))
    if unknown_u:
        violations.append("Unknown unqualified columns: " + ", ".join(dict.fromkeys(unknown_u)))

    return (len(violations) == 0), violations


# =============================================================================
# Deep Error Analysis helpers (ported from error_analysis_summary.py)
# =============================================================================

COMPONENT_ORDER = [
    "SELECT", "FROM / TABLE", "JOIN", "WHERE",
    "GROUP BY", "HAVING", "ORDER BY", "LIMIT",
    "AGGREGATION", "NESTED QUERY / SUBQUERY",
]


def _parse_component_body_ast(c: str):
    import sqlglot
    _, _, body = c.partition(":")
    body_s = (body or c).strip()
    if body_s.lower().startswith("having "):
        body_s = body_s[7:].strip()
    if body_s.lower().startswith("distinct "):
        body_s = body_s[9:].strip()
    if not body_s:
        return None
    try:
        return sqlglot.parse_one(body_s, read="mysql")
    except Exception:
        return None


def _is_nested_query_component(c: str) -> bool:
    from sqlglot import exp
    ast = _parse_component_body_ast(c)
    return bool(ast is not None and (ast.find(exp.Select) is not None or ast.find(exp.Subquery) is not None))


def _is_aggregation_component(c: str) -> bool:
    from sqlglot import exp
    ast = _parse_component_body_ast(c)
    return bool(ast is not None and ast.find(exp.AggFunc) is not None)


def _component_category(c: str) -> str:
    prefix, _, body = c.partition(":")
    body_l  = body.lower().strip()
    prefix_l = prefix.lower().strip()
    if _is_nested_query_component(c): return "NESTED QUERY / SUBQUERY"
    if prefix_l == "table":           return "FROM / TABLE"
    if prefix_l == "joinon":          return "JOIN"
    if prefix_l == "where":           return "WHERE"
    if prefix_l == "group":
        return "HAVING" if " having " in f" {body_l} " else "GROUP BY"
    if prefix_l == "order":           return "ORDER BY"
    if prefix_l == "limit":           return "LIMIT"
    if prefix_l == "sel":
        return "AGGREGATION" if _is_aggregation_component(c) else "SELECT"
    if _is_aggregation_component(c):  return "AGGREGATION"
    return prefix.upper() or "UNKNOWN"


def _read_breakdown_file(test_id: int, breakdown_dir: Path = BREAKDOWN_DIR) -> Optional[str]:
    bd = breakdown_dir / f"breakdown_test{test_id:02d}.txt"
    return bd.read_text(encoding="utf-8") if bd.exists() else None


def _parse_breakdown_splade(bd_text: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    m = re.search(r"Allowed Tables \((\d+)\):(.+?)(?=\n\n|\Z)", bd_text, re.DOTALL)
    if m:
        result["allowed_tables"] = [ln.strip().lstrip("- ") for ln in m.group(2).splitlines() if ln.strip().startswith("-")]
    m = re.search(r"SPLADE Candidates Raw \((\d+)\)[^:]*:(.+?)(?=\n\n|\Z)", bd_text, re.DOTALL)
    if m:
        result["splade_count"] = int(m.group(1))
        result["splade_candidates"] = [re.sub(r"^\s*\d+\.\s*", "", ln).strip() for ln in m.group(2).splitlines() if re.search(r"^\s*\d+\.", ln)]
    m = re.search(r"Final Columns After Reasoning \((\d+)\):(.+?)(?=\n\n|\Z)", bd_text, re.DOTALL)
    if m:
        result["final_columns"] = [re.sub(r"^\s*\d+\.\s*", "", ln).strip() for ln in m.group(2).splitlines() if re.search(r"^\s*\d+\.", ln)]
    for key, pat in [
        ("intent",                   r"intent\s+:\s*(.+)"),
        ("required_tables",          r"required_tables\s+:\s*(.+)"),
        ("join_needed",              r"join_needed\s+:\s*(\S+)"),
        ("nested_needed",            r"nested_needed\s+:\s*(\S+)"),
        ("nested_pattern",           r"nested_pattern\s+:\s*(\S+)"),
        ("advanced_aggregation_needed", r"advanced_aggregation_needed\s*:\s*(\S+)"),
    ]:
        mm = re.search(pat, bd_text)
        if mm:
            result[key] = mm.group(1).strip()
    mm = re.search(r"reasoning_steps:(.*?)(?=\n\n|Structured Query Decomposition Trace RAW|\Z)", bd_text, re.DOTALL)
    if mm:
        result["reasoning_steps"] = mm.group(1).strip()
    return result


def analyze_root_causes(r: "TestResult") -> List[str]:
    ignore_ob = not _question_requires_order_by(r.question)
    gold_comp = extract_components(r.gold_sql, ignore_order_by=ignore_ob)
    pred_comp = extract_components(r.pred_sql, ignore_order_by=ignore_ob)
    missing  = gold_comp - pred_comp
    extra    = pred_comp - gold_comp
    
    causes: List[str] = []
    miss_cats  = {_component_category(c) for c in missing}
    extra_cats = {_component_category(c) for c in extra}
    
    if r.schema_violations:
        causes.append("[SCHEMA HALLUCINATION] Pred SQL menggunakan kolom/tabel yang tidak ada di skema.")
        causes.append(f"  Pelanggaran: {' | '.join(r.schema_violations)}")
    if r.execution_error:
        causes.append("[EXECUTION ERROR] Pred SQL gagal dieksekusi di database.")
    if "NESTED QUERY / SUBQUERY" in miss_cats and "NESTED QUERY / SUBQUERY" not in extra_cats:
        causes.append("[MISSING SUBQUERY] Gold SQL menggunakan subquery, tapi Pred tidak.")
    if "NESTED QUERY / SUBQUERY" not in miss_cats and "NESTED QUERY / SUBQUERY" in extra_cats:
        causes.append("[SPURIOUS SUBQUERY] Pred SQL menambahkan subquery yang tidak diperlukan.")
    if "JOIN" in miss_cats:
        causes.append("[MISSING JOIN] Gold SQL memerlukan JOIN, tapi Pred tidak menggunakannya.")
    if "FROM / TABLE" in miss_cats:
        causes.append("[WRONG TABLE] Tabel yang diperlukan tidak ada di Pred SQL.")
    if "SELECT" in miss_cats or "AGGREGATION" in miss_cats:
        causes.append("[SELECT MISMATCH] Kolom/agregasi yang dipilih berbeda dari Gold.")
    if "WHERE" in miss_cats:
        causes.append("[MISSING WHERE] Kondisi filter hilang di Pred SQL.")
    if "WHERE" in extra_cats:
        causes.append("[EXTRA WHERE] Pred SQL menambahkan filter yang tidak diperlukan.")
    if "GROUP BY" in miss_cats:
        causes.append("[MISSING GROUP BY] Pred SQL tidak melakukan pengelompokan yang diperlukan.")
    if "GROUP BY" in extra_cats:
        causes.append("[EXTRA GROUP BY] Pred SQL mengelompokkan data secara tidak perlu.")
    if "HAVING" in miss_cats:
        causes.append("[MISSING HAVING] Kondisi HAVING tidak ada di Pred SQL.")
    if "ORDER BY" in miss_cats:
        causes.append("[MISSING ORDER BY] Pengurutan hilang di Pred SQL.")
    if "ORDER BY" in extra_cats:
        causes.append("[EXTRA ORDER BY] Pred SQL menambahkan pengurutan yang tidak diperlukan.")
    if "LIMIT" in miss_cats or "LIMIT" in extra_cats:
        causes.append("[LIMIT MISMATCH] Nilai LIMIT berbeda antara Gold dan Pred.")
    if not causes and r.execution_match is False:
        causes.append("[SEMANTIC MISMATCH] Struktur komponen mirip tapi hasil eksekusi berbeda (kemungkinan nilai literal atau urutan row).")
    if not causes and r.execution_match is True:
        causes.append("[CORRECT] Pred SQL menghasilkan hasil yang benar secara eksekusi.")
    if not causes:
        causes.append("[UNKNOWN] Tidak dapat menentukan root cause secara otomatis.")
    return causes


def _parse_steps_list(steps_raw: str) -> List[str]:
    """Parse stringified Python list of QD steps cleanly into a list of strings."""
    import ast as _ast
    s = (steps_raw or "").strip()
    if not s or s == "[]":
        return []
    try:
        parsed = _ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [ln.strip() for ln in s.splitlines() if ln.strip()]


def _parse_prompt_schema_for_deep(sql_prompt: str) -> Tuple[List[Tuple[str, List[str]]], str]:
    """Extract ([(table, [cols...]), ...], fk_line) from the schema header of sql_prompt."""
    schema_part = (sql_prompt or "").split("### Question:")[0].strip()
    table_cols: List[Tuple[str, List[str]]] = []
    fk_line = ""
    for ln in schema_part.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("-- FK:"):
            fk_line = ln[6:].strip()
            continue
        if ":" in ln:
            tname, cols_str = ln.split(":", 1)
            cols = [c.strip() for c in cols_str.split(",") if c.strip()]
            table_cols.append((tname.strip(), cols))
    return table_cols, fk_line


def _load_stage_lookup(results_dir: Path) -> Dict[Tuple[str, int], Dict[str, str]]:
    """Muat stage_analysis_per_query.csv bila tersedia untuk menampilkan AST recall & kolom terlewat."""
    p = results_dir / "03_stage_splade_qd" / "stage_analysis_per_query.csv"
    out: Dict[Tuple[str, int], Dict[str, str]] = {}
    if not p.exists():
        return out
    try:
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                out[(row["mode"].strip(), int(row["test_id"]))] = row
    except Exception:
        pass
    return out


def _format_deep_analysis(
    r: "TestResult",
    *,
    mode: str,
    bd: Optional[Dict[str, Any]] = None,
    st_row: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Render deep error analysis lines for one TestResult."""
    SEP = "=" * 72
    sep = "-" * 72
    lines: List[str] = []

    # Component sets
    ignore_ob = not _question_requires_order_by(r.question)
    gold_comp = extract_components(r.gold_sql, ignore_order_by=ignore_ob)
    pred_comp = extract_components(r.pred_sql, ignore_order_by=ignore_ob)
    missing  = gold_comp - pred_comp
    extra    = pred_comp - gold_comp
    matching = gold_comp & pred_comp

    ex_str  = f"EX={int(r.execution_match)}" if r.execution_match is not None else "EX=?"
    status  = "[OK] CORRECT" if r.execution_match is True else ("[!!] WRONG" if r.execution_match is False else "[?] UNKNOWN")

    lines += [SEP,
              f"DEEP ERROR ANALYSIS - TEST {r.test_id:02d} [{r.difficulty_type}]",
              f"Mode: {mode.upper()}",
              SEP, ""]

    # Overview
    lines.append("[OVERVIEW]")
    lines.append(f"  Status       : {status}")
    lines.append(f"  Scores       : {ex_str} | F1={r.f1:.4f} | P={r.precision:.4f} | R={r.recall:.4f}")
    lines.append(f"  Components   : TP={r.tp}, FP={r.fp}, FN={r.fn}")
    lines.append(f"  Schema Valid : {r.schema_valid}")
    if r.schema_violations:
        lines.append(f"  Schema Errors: {' | '.join(r.schema_violations)}")
    if r.execution_error:
        lines.append(f"  Exec Error   : {r.execution_error}")
    lines.append("")

    # Query
    lines += [sep, "[QUERY]", f"  {r.question}", ""]

    # SQL Comparison
    lines += [sep, "[SQL COMPARISON]",
              "  GOLD:", f"    {_one_line(r.gold_sql)}", "",
              "  PRED:", f"    {_one_line(r.pred_sql)}", ""]

    # Component Matching
    lines += [sep, "[COMPONENT MATCHING]", ""]
    if matching:
        lines.append(f"  [OK] MATCHED ({len(matching)}):")
        for c in sorted(matching):
            lines.append(f"      [{_component_category(c):22s}] {c}")
        lines.append("")
    if missing:
        lines.append(f"  [!!] MISSING from PRED -- in GOLD but absent in PRED ({len(missing)}):")
        _mbc: Dict[str, List[str]] = {}
        for c in missing:
            _mbc.setdefault(_component_category(c), []).append(c)
        for cat in COMPONENT_ORDER:
            if cat in _mbc:
                lines.append(f"      [{cat}]")
                for item in sorted(_mbc[cat]):
                    lines.append(f"        - {item}")
        lines.append("")
    if extra:
        lines.append(f"  [++] EXTRA in PRED -- not in GOLD ({len(extra)}):")
        _ebc: Dict[str, List[str]] = {}
        for c in extra:
            _ebc.setdefault(_component_category(c), []).append(c)
        for cat in COMPONENT_ORDER:
            if cat in _ebc:
                lines.append(f"      [{cat}]")
                for item in sorted(_ebc[cat]):
                    lines.append(f"        + {item}")
        lines.append("")
    if not missing and not extra:
        lines += ["  (Semua komponen SQL cocok)", ""]

    # Root Cause
    lines += [sep, "[ERROR ROOT CAUSE ANALYSIS]", ""]
    causes = analyze_root_causes(r)
    for c in causes:
        lines.append(f"  [*] {c}")
    lines.append("")

    # SPLADE Schema Retrieval (dari JSONL sql_prompt & metadata)
    table_cols, fk_line = _parse_prompt_schema_for_deep(r.sql_prompt)
    lines += [sep, "[SCHEMA RETRIEVAL - SPLADE]", ""]
    if mode in MODES_WITH_SPLADE:
        n_cols = sum(len(cs) for _, cs in table_cols) or r.splade_candidate_count
        n_tbls = len(table_cols)
        lat_str = f"{r.splade_latency_s:.3f}s" if r.splade_latency_s is not None else "N/A"
        lines.append(f"  Status        : AKTIF (top-{r.splade_candidate_count or n_cols} kolom)")
        if st_row:
            col_rec = float(st_row["col_recall"])
            tbl_rec = float(st_row["table_recall"])
            full_hit = st_row["col_full_hit"]
            missed = st_row.get("missed_cols", "").strip()
            lines.append(f"  Ringkasan     : {n_cols} kolom dari {n_tbls} tabel | Latensi: {lat_str}")
            lines.append(f"  Retrieval AST : Column Recall={col_rec:.4f} (Full Hit: {full_hit}) | Table Recall={tbl_rec:.4f}")
        else:
            rec_str = f"{r.splade_recall:.4f}" if r.splade_recall is not None else "N/A"
            lines.append(f"  Ringkasan     : {n_cols} kolom dari {n_tbls} tabel | Recall (JSONL): {rec_str} | Latensi: {lat_str}")
            missed = ""
        if table_cols:
            lines.append("  Kolom Terambil:")
            for tbl, cs in table_cols:
                lines.append(f"    - {tbl}: {', '.join(cs)}")
        lines.append(f"  Relasi FK     : {fk_line if fk_line else '(tidak ada — hanya 1 tabel atau tidak ada konstrain FK)'}")
        if st_row:
            if missed:
                missed_fmt = ", ".join(m.strip() for m in missed.split("|") if m.strip())
                lines.append(f"  Kolom Gold Terlewat : {missed_fmt}")
            else:
                lines.append("  Kolom Gold Terlewat : (tidak ada — seluruh kolom acuan terambil)")
    else:
        n_cols = sum(len(cs) for _, cs in table_cols) or r.splade_candidate_count
        n_tbls = len(table_cols)
        lines.append(f"  Status        : NONAKTIF (menggunakan skema penuh: {n_cols} kolom dari {n_tbls} tabel + FK)")
    lines.append("")

    # Query Decomposition (QD) (dari JSONL)
    lines += [sep, "[QUERY DECOMPOSITION (QD)]", ""]
    if mode in MODES_WITH_COT:
        qd_lat = f"{r.reasoning_latency_s:.3f}s" if r.reasoning_latency_s is not None else "N/A"
        parsed_steps = _parse_steps_list(r.steps)
        parse_lbl = f"[OK] BERHASIL ({r.n_steps} langkah)" if r.decomp_parse_ok else "[!!] GAGAL PARSING (fallback tanpa Steps)"
        lines.append("  Status        : AKTIF")
        lines.append(f"  Parse Status  : {parse_lbl} | Latensi: {qd_lat}")
        if parsed_steps:
            lines.append("  Steps         :")
            for idx_s, st in enumerate(parsed_steps, 1):
                lines.append(f"    {idx_s}. {st}")
        else:
            lines.append("  Steps         : (kosong — fallback ke prompt SQL tanpa blok Steps)")
    else:
        lines.append("  Status        : NONAKTIF")
    lines.append("")

    # SPLADE & Breakdown Integration (legacy breakdown file jika tersedia)
    if bd:
        allowed = bd.get("allowed_tables", [])
        splade  = bd.get("splade_candidates", [])
        final_cols = bd.get("final_columns", [])
        lines += [sep, "[SCHEMA RETRIEVAL - SPLADE (dari breakdown file)]", ""]
        lines.append(f"  Allowed Tables ({len(allowed)}): {', '.join(allowed)}")
        lines.append(f"  SPLADE Candidates Raw ({len(splade)}):")
        for i, c in enumerate(splade, 1):
            lines.append(f"    {i:3d}. {c}")
        lines.append(f"  Final Columns After Reasoning ({len(final_cols)}): {', '.join(final_cols)}")
        lines.append("")

        lines += [sep, "[QUERY DECOMPOSITION - CoT REASONING TRACE (dari breakdown file)]", ""]
        lines.append(f"  intent                     : {bd.get('intent', '(none)')}")
        lines.append(f"  required_tables            : {bd.get('required_tables', '?')}")
        lines.append(f"  join_needed                : {bd.get('join_needed', '?')}")
        lines.append(f"  nested_needed              : {bd.get('nested_needed', '?')}")
        lines.append(f"  nested_pattern             : {bd.get('nested_pattern', '?')}")
        lines.append(f"  advanced_aggregation_needed: {bd.get('advanced_aggregation_needed', '?')}")
        rs = bd.get("reasoning_steps", "").strip()
        if rs:
            lines.append("  reasoning_steps:")
            for rl in rs.splitlines():
                lines.append(f"    {rl}")
        lines.append("")

        # Diagnosis
        lines += [sep, "[REASONING vs GOLD SQL DIAGNOSIS]", ""]
        diags: List[str] = []
        gold_has_join = " join " in r.gold_sql.lower()
        cot_join = (bd.get("join_needed", "").lower() == "true")
        if gold_has_join and not cot_join:
            diags.append("[!] Gold SQL memerlukan JOIN, tapi CoT memprediksi join_needed=False.")
        if not gold_has_join and cot_join:
            diags.append("[!] CoT memprediksi join_needed=True, tapi Gold SQL tidak menggunakan JOIN.")
        gold_has_sub = "(select" in r.gold_sql.lower()
        cot_nested = (bd.get("nested_needed", "").lower() == "true")
        if gold_has_sub and not cot_nested:
            diags.append("[!] Gold SQL menggunakan subquery, tapi CoT memprediksi nested_needed=False.")
        if not gold_has_sub and cot_nested:
            diags.append("[!] CoT memprediksi nested_needed=True, tapi Gold SQL tidak menggunakan subquery.")
        splade_lc = [s.lower() for s in splade]
        gold_col_pats = re.findall(r"\b([a-z_]+)\.([a-z_]+)\b", r.gold_sql.lower())
        missing_from_splade = [
            f"{tbl}.{col}" for tbl, col in gold_col_pats
            if f"{tbl}.{col}" not in splade_lc and tbl not in ("ed", "ee", "td", "rd")
        ]
        if missing_from_splade:
            diags.append(f"[!] Kolom gold tidak ada di SPLADE candidates: {', '.join(set(missing_from_splade))}")
        if not diags:
            diags.append("[OK] Tidak ada perbedaan signifikan antara CoT reasoning dan Gold SQL (structural).")
        for d in diags:
            lines.append(f"  {d}")
        lines.append("")

    lines.append(SEP)
    return lines


def write_deep_error_analysis(
    results_by_mode: Dict[str, List["TestResult"]],
    modes: List[str],
    out_dir: Path,
    *,
    only_failures: bool = False,
    breakdown_dir: Path = BREAKDOWN_DIR,
) -> None:
    """
    Write per-test deep error analysis files, one per mode.
    Files: <out_dir>/<mode>/deep_error_analysis_<mode>.txt
    Also writes a combined file: deep_error_analysis_all.txt
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    by_mode_dir = out_dir / "05_by_mode"
    err_dir = out_dir / "04_error_analysis"
    by_mode_dir.mkdir(parents=True, exist_ok=True)
    err_dir.mkdir(parents=True, exist_ok=True)
    stage_lookup = _load_stage_lookup(out_dir)
    combined_lines: List[str] = []

    for mode in modes:
        mode_dir = by_mode_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        results = results_by_mode.get(mode, [])
        mode_lines: List[str] = [
            "=" * 72,
            f"  DEEP ERROR ANALYSIS — MODE: {mode.upper()}",
            "=" * 72, "",
        ]
        sorted_results = sorted(results, key=lambda r: r.test_id)
        for r in sorted_results:
            if only_failures and r.execution_match is not True and r.f1 >= 1.0:
                continue
            bd_text = _read_breakdown_file(r.test_id, breakdown_dir)
            bd = _parse_breakdown_splade(bd_text) if bd_text else None
            st_row = stage_lookup.get((mode, r.test_id))
            lines = _format_deep_analysis(r, mode=mode, bd=bd, st_row=st_row)
            mode_lines.extend(lines)
            mode_lines.append("")

        # Per-mode file
        out_path = mode_dir / "deep_error_analysis.txt"
        out_path.write_text("\n".join(mode_lines), encoding="utf-8")
        print(f"[DEEP] {mode:18s} -> 05_by_mode/{mode}/{out_path.name}  ({len(sorted_results)} tests)")
        combined_lines.extend(mode_lines)
        combined_lines.append("")

    # Combined
    combined_path = err_dir / "deep_error_analysis_all.txt"
    combined_path.write_text("\n".join(combined_lines), encoding="utf-8")
    print(f"[DEEP] Combined           -> 04_error_analysis/{combined_path.name}")


# =============================================================================
# PRF1
# =============================================================================

@dataclass
class PRF1:
    precision: float
    recall: float
    f1: float
    present: bool = False


def prf1(pred: Set[str], gold: Set[str]) -> Tuple[PRF1, int, int, int]:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    present   = (tp + fp + fn) > 0
    return PRF1(precision=precision, recall=recall, f1=f1, present=present), tp, fp, fn


def component_prf1_by_prefix(pred: Set[str], gold: Set[str]) -> Dict[str, PRF1]:
    """Compute PRF1 separately for each component prefix."""
    results: Dict[str, PRF1] = {}
    for pfx in COMPONENT_PREFIXES:
        pred_pfx = {c for c in pred if c.startswith(f"{pfx}:")}
        gold_pfx = {c for c in gold if c.startswith(f"{pfx}:")}
        score, _, _, _ = prf1(pred_pfx, gold_pfx)
        results[pfx] = score
    return results


# =============================================================================
# PostgreSQL Execution Accuracy
# =============================================================================

def _normalize_rows(rows: List[Tuple]) -> List[str]:
    def _val(v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, (bytes, bytearray)):
            return v.decode("utf-8", errors="replace")
        return v if isinstance(v, (int, float, str, bool)) else str(v)
    return [json.dumps([_val(v) for v in row], ensure_ascii=False) for row in rows]


def try_ex_postgres(
    *,
    pg_url: str = "",
    host: str = "localhost",
    port: int = 5432,
    user: str = "postgres",
    password: str = "",
    database: str = "llm_text_to_sql",
    schema: str = "public",
    pred_sql: str,
    gold_sql: str,
) -> Tuple[Optional[bool], Optional[str]]:
    try:
        import psycopg2  # type: ignore
    except ImportError:
        return None, "psycopg2 not installed"

    try:
        if pg_url:
            u = urllib.parse.urlsplit(pg_url)
            host     = u.hostname or host
            port     = u.port or port
            user     = u.username or user
            password = u.password or password
            if u.path:
                database = u.path.lstrip("/") or database
            if u.query:
                qs = urllib.parse.parse_qs(u.query)
                if "schema" in qs:
                    schema = qs["schema"][0]

        conn = psycopg2.connect(host=host, port=port, user=user, password=password, dbname=database)
        conn.autocommit = True
        cur = conn.cursor()
        if schema:
            try:
                cur.execute(f"SET search_path = {schema}, public;")
            except Exception:
                pass

        def run(sql: str) -> List[Tuple]:
            sql = _strip_semi(_clean_sql(sql)).replace("`", "").replace("\\'", "''")
            cur.execute(sql)
            return [tuple(r) for r in cur.fetchall()]

        gold_rows = run(gold_sql)
        pred_rows = run(pred_sql)

        if not _has_order_by(gold_sql):
            return (sorted(_normalize_rows(gold_rows)) == sorted(_normalize_rows(pred_rows))), None
        else:
            return (_normalize_rows(gold_rows) == _normalize_rows(pred_rows)), None
    except Exception as exc:
        return False, f"PostgreSQL: {exc}"
    finally:
        try: conn.close()
        except Exception: pass


# =============================================================================
# JSONL reader
# =============================================================================

def iter_records(path: Path) -> Iterable[Dict[str, Any]]:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict) and "test_id" in obj:
            yield obj


# =============================================================================
# Per-test evaluation
# =============================================================================

@dataclass
class TestResult:
    # Identity
    test_id:        int    = 0
    mode:           str    = ""
    difficulty_type: str   = "Unknown"
    question:       str    = ""
    gold_sql:       str    = ""
    pred_sql:       str    = ""

    # Component matching (computed by evaluasi_q1.py)
    precision:      float  = 0.0
    recall:         float  = 0.0
    f1:             float  = 0.0
    exact_match:    bool   = False
    tp:             int    = 0
    fp:             int    = 0
    fn:             int    = 0

    # Component PRF1 per prefix
    table_f1:       float  = 0.0
    sel_f1:         float  = 0.0
    joinon_f1:      float  = 0.0
    where_f1:       float  = 0.0
    group_f1:       float  = 0.0
    order_f1:       float  = 0.0
    limit_f1:       float  = 0.0

    table_present:  bool   = False
    sel_present:    bool   = False
    joinon_present: bool   = False
    where_present:  bool   = False
    group_present:  bool   = False
    order_present:  bool   = False
    limit_present:  bool   = False

    # Gold SQL characteristics
    gold_is_join:      bool = False
    gold_is_subquery:  bool = False
    gold_has_agg:      bool = False

    # Execution Accuracy
    execution_match:   Optional[bool]  = None   # None = not evaluated
    execution_error:   Optional[str]   = None
    pred_sql_exec_ok:  Optional[bool]  = None
    gold_sql_exec_ok:  Optional[bool]  = None

    # Schema Validity
    schema_valid:      int             = 0
    schema_violations: List[str]       = field(default_factory=list)

    # Latency (detik) — dari q1_evaluator.py JSONL
    runtime_s:               Optional[float] = None   # = total_latency_s
    splade_latency_s:        Optional[float] = None
    reasoning_latency_s:     Optional[float] = None
    sql_gen_initial_latency_s:    Optional[float] = None
    sql_gen_correction_latency_s: Optional[float] = None
    sql_gen_latency_s:       Optional[float] = None

    # SPLADE Retrieval Quality — dari q1_evaluator.py JSONL
    splade_candidate_count:  int   = 0
    splade_recall:           Optional[float] = None

    # Query Decomp reasoning flags — dari q1_evaluator.py JSONL
    decomp_parse_ok:         Optional[bool]  = None
    prompt_tokens:           int             = 0
    n_steps:                 int             = 0
    steps:                   str             = ""
    sql_prompt:              str             = ""

    # Error from runner
    runner_error:      Optional[str]   = None


def evaluate_record(
    rec: Dict[str, Any],
    *,
    mode: str,
    db_schema: Dict[str, Set[str]],
    ex_fn=None,
) -> TestResult:
    test_id    = rec.get("test_id", 0)
    # Support both q1_evaluator.py output fields and legacy field names
    q_type     = rec.get("difficulty_type") or rec.get("type", "Unknown")
    question   = rec.get("nl_query") or rec.get("question", "")
    gold_sql   = _clean_sql(rec.get("gold_sql", ""))
    pred_sql   = _clean_sql(rec.get("pred_sql", ""))
    error      = rec.get("error")
    runtime_s  = rec.get("total_latency_s") if rec.get("total_latency_s") is not None else rec.get("runtime_s")

    def _opt_bool(key: str) -> Optional[bool]:
        v = rec.get(key)
        if v is None: return None
        if isinstance(v, bool): return v
        if isinstance(v, int): return bool(v)
        if isinstance(v, str): return v.lower() in ("true", "1")
        return None

    def _opt_float(key: str) -> Optional[float]:
        v = rec.get(key)
        try: return float(v) if v is not None else None
        except (TypeError, ValueError): return None

    r = TestResult(
        test_id        = int(test_id) if str(test_id).isdigit() else 0,
        mode           = mode,
        difficulty_type= q_type,
        question       = question,
        gold_sql       = gold_sql,
        pred_sql       = pred_sql,
        runner_error   = str(error) if error else None,
        runtime_s      = float(runtime_s) if runtime_s is not None else None,
        # Latency breakdown dari q1_evaluator.py
        splade_latency_s             = _opt_float("splade_latency_s"),
        reasoning_latency_s          = _opt_float("reasoning_latency_s"),
        sql_gen_initial_latency_s    = _opt_float("sql_gen_initial_latency_s"),
        sql_gen_correction_latency_s = _opt_float("sql_gen_correction_latency_s"),
        sql_gen_latency_s            = _opt_float("sql_gen_latency_s"),
        # SPLADE Retrieval Quality
        splade_candidate_count = int(rec.get("splade_candidate_count", 0) or 0),
        splade_recall        = _opt_float("splade_recall"),
        # Query Decomp reasoning
        decomp_parse_ok      = _opt_bool("decomp_parse_ok"),
        prompt_tokens        = int(rec.get("prompt_tokens", 0) or 0),
        n_steps              = int(rec.get("n_steps", 0) or 0),
        steps                = str(rec.get("steps", "")),
        sql_prompt           = str(rec.get("sql_prompt", "") or ""),
        # Execution (pre-computed)
        pred_sql_exec_ok = _opt_bool("pred_sql_exec_ok"),
        gold_sql_exec_ok = _opt_bool("gold_sql_exec_ok"),
    )

    # Gold SQL characteristics
    r.gold_is_join     = _is_join_query(gold_sql)
    r.gold_is_subquery = _has_subquery(gold_sql)
    r.gold_has_agg     = _has_aggregation(gold_sql)

    # Component matching
    ignore_ob = not _question_requires_order_by(question)
    gold_comp = extract_components(gold_sql, ignore_order_by=ignore_ob)
    pred_comp = extract_components(pred_sql, ignore_order_by=ignore_ob)
    score, tp, fp, fn = prf1(pred_comp, gold_comp)
    r.precision, r.recall, r.f1 = score.precision, score.recall, score.f1
    r.tp, r.fp, r.fn = tp, fp, fn
    r.exact_match = bool(pred_comp and pred_comp == gold_comp)

    # Per-prefix PRF1
    pfx_scores = component_prf1_by_prefix(pred_comp, gold_comp)
    r.table_f1,  r.table_present  = pfx_scores["TABLE"].f1,  pfx_scores["TABLE"].present
    r.sel_f1,    r.sel_present    = pfx_scores["SEL"].f1,    pfx_scores["SEL"].present
    r.joinon_f1, r.joinon_present = pfx_scores["JOINON"].f1, pfx_scores["JOINON"].present
    r.where_f1,  r.where_present  = pfx_scores["WHERE"].f1,  pfx_scores["WHERE"].present
    r.group_f1,  r.group_present  = pfx_scores["GROUP"].f1,  pfx_scores["GROUP"].present
    r.order_f1,  r.order_present  = pfx_scores["ORDER"].f1,  pfx_scores["ORDER"].present
    r.limit_f1,  r.limit_present  = pfx_scores["LIMIT"].f1,  pfx_scores["LIMIT"].present

    # Schema Validity — gunakan pre-computed dari JSONL jika ada
    pre_schema_valid = _opt_bool("sql_initial_schema_valid")
    if pre_schema_valid is not None:
        r.schema_valid = 1 if pre_schema_valid else 0
        r.schema_violations = []
    elif pred_sql:
        ok, viols = validate_sql_schema(pred_sql, db_schema)
        r.schema_valid      = 1 if ok else 0
        r.schema_violations = viols

    # Execution Accuracy:
    # 1) Gunakan pre-computed dari JSONL (tidak perlu DB)
    pre_ex = _opt_bool("execution_match")
    if pre_ex is not None:
        r.execution_match = pre_ex
    # 2) Jika ex_fn tersedia (DB aktif), re-evaluate dan override
    if ex_fn is not None and pred_sql and gold_sql and not error:
        try:
            ex_val, ex_err = ex_fn(pred_sql=pred_sql, gold_sql=gold_sql)
            r.execution_match = ex_val
            r.execution_error = ex_err
        except Exception as exc:
            r.execution_match = False
            r.execution_error = str(exc)

    return r


# =============================================================================
# Aggregate stats helpers
# =============================================================================

@dataclass
class AggStats:
    n:                   int   = 0
    tp_total:            int   = 0
    fp_total:            int   = 0
    fn_total:            int   = 0
    em_hits:             int   = 0
    ex_hits:             int   = 0
    ex_total:            int   = 0
    ex_errors:           int   = 0
    schema_valid_total:  int   = 0
    rt_total:            float = 0.0
    rt_count:            int   = 0
    # Per-prefix component F1 sums (for macro avg)
    table_f1_sum:  float = 0.0
    sel_f1_sum:    float = 0.0
    joinon_f1_sum: float = 0.0
    where_f1_sum:  float = 0.0
    group_f1_sum:  float = 0.0
    order_f1_sum:  float = 0.0
    limit_f1_sum:  float = 0.0

    table_present_cnt:  int = 0
    sel_present_cnt:    int = 0
    joinon_present_cnt: int = 0
    where_present_cnt:  int = 0
    group_present_cnt:  int = 0
    order_present_cnt:  int = 0
    limit_present_cnt:  int = 0

    table_exact_cnt:    int = 0
    sel_exact_cnt:      int = 0
    joinon_exact_cnt:   int = 0
    where_exact_cnt:    int = 0
    group_exact_cnt:    int = 0
    order_exact_cnt:    int = 0
    limit_exact_cnt:    int = 0
    # Latency breakdown sums
    splade_lat_sum:       float = 0.0
    splade_lat_count:     int   = 0
    reasoning_lat_sum:    float = 0.0
    reasoning_lat_count:  int   = 0
    sql_init_lat_sum:     float = 0.0
    sql_init_lat_count:   int   = 0
    sql_corr_lat_sum:     float = 0.0
    sql_corr_lat_count:   int   = 0
    sql_gen_lat_sum:      float = 0.0
    sql_gen_lat_count:    int   = 0
    # SPLADE Retrieval Quality
    splade_cand_sum:      int   = 0
    col_recall_sum:       float = 0.0
    col_recall_count:     int   = 0
    # Query Decomp reasoning
    parse_total:          int   = 0
    parse_ok:             int   = 0
    # CoT Reasoning Quality
    join_pred_correct:    int   = 0   # join_needed_pred == join_needed_gold
    join_pred_count:      int   = 0
    nested_pred_correct:  int   = 0   # nested_needed_pred == nested_needed_gold
    nested_pred_count:    int   = 0
    heuristic_override_n: int   = 0
    reasoning_retry_sum:  int   = 0
    # SQL Self-Correction
    self_correction_n:    int   = 0
    schema_viol_sum:      int   = 0

    def add(self, r: "TestResult") -> None:
        self.n            += 1
        self.tp_total     += r.tp
        self.fp_total     += r.fp
        self.fn_total     += r.fn
        if r.exact_match:
            self.em_hits  += 1
        self.schema_valid_total += r.schema_valid
        if r.runtime_s is not None:
            self.rt_total += r.runtime_s
            self.rt_count += 1
        if r.execution_match is not None:
            self.ex_total += 1
            if r.execution_match:
                self.ex_hits += 1
            if r.execution_error:
                self.ex_errors += 1

        if r.decomp_parse_ok is not None:
            self.parse_total += 1
            if r.decomp_parse_ok:
                self.parse_ok += 1
        if r.table_present:
            self.table_f1_sum  += r.table_f1
            self.table_present_cnt += 1
            if r.table_f1 == 1.0: self.table_exact_cnt += 1
        if r.sel_present:
            self.sel_f1_sum    += r.sel_f1
            self.sel_present_cnt += 1
            if r.sel_f1 == 1.0: self.sel_exact_cnt += 1
        if r.joinon_present:
            self.joinon_f1_sum += r.joinon_f1
            self.joinon_present_cnt += 1
            if r.joinon_f1 == 1.0: self.joinon_exact_cnt += 1
        if r.where_present:
            self.where_f1_sum  += r.where_f1
            self.where_present_cnt += 1
            if r.where_f1 == 1.0: self.where_exact_cnt += 1
        if r.group_present:
            self.group_f1_sum  += r.group_f1
            self.group_present_cnt += 1
            if r.group_f1 == 1.0: self.group_exact_cnt += 1
        if r.order_present:
            self.order_f1_sum  += r.order_f1
            self.order_present_cnt += 1
            if r.order_f1 == 1.0: self.order_exact_cnt += 1
        if r.limit_present:
            self.limit_f1_sum  += r.limit_f1
            self.limit_present_cnt += 1
            if r.limit_f1 == 1.0: self.limit_exact_cnt += 1
        # Latency breakdown
        if r.splade_latency_s is not None:
            self.splade_lat_sum += r.splade_latency_s
            self.splade_lat_count += 1
        if r.reasoning_latency_s is not None:
            self.reasoning_lat_sum += r.reasoning_latency_s
            self.reasoning_lat_count += 1
        if r.sql_gen_initial_latency_s is not None:
            self.sql_init_lat_sum += r.sql_gen_initial_latency_s
            self.sql_init_lat_count += 1
        if r.sql_gen_correction_latency_s is not None:
            self.sql_corr_lat_sum += r.sql_gen_correction_latency_s
            self.sql_corr_lat_count += 1
        if r.sql_gen_latency_s is not None:
            self.sql_gen_lat_sum += r.sql_gen_latency_s
            self.sql_gen_lat_count += 1
        # SPLADE Retrieval
        self.splade_cand_sum += r.splade_candidate_count
        if r.splade_recall is not None:
            self.col_recall_sum += r.splade_recall
            self.col_recall_count += 1

    @property
    def micro_precision(self) -> float:
        return self.tp_total / (self.tp_total + self.fp_total) if (self.tp_total + self.fp_total) else 0.0

    @property
    def micro_recall(self) -> float:
        return self.tp_total / (self.tp_total + self.fn_total) if (self.tp_total + self.fn_total) else 0.0

    @property
    def micro_f1(self) -> float:
        p, r = self.micro_precision, self.micro_recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    @property
    def em_rate(self) -> float:
        return self.em_hits / self.n if self.n else 0.0

    @property
    def ex_rate(self) -> Optional[float]:
        return self.ex_hits / self.ex_total if self.ex_total else None

    @property
    def schema_rate(self) -> float:
        return self.schema_valid_total / self.n if self.n else 0.0

    @property
    def parse_rate(self) -> Optional[float]:
        return self.parse_ok / self.parse_total if self.parse_total else None

    @property
    def avg_runtime(self) -> Optional[float]:
        return self.rt_total / self.rt_count if self.rt_count else None

    @property
    def avg_splade_lat(self) -> Optional[float]:
        return self.splade_lat_sum / self.splade_lat_count if self.splade_lat_count else None

    @property
    def avg_reasoning_lat(self) -> Optional[float]:
        return self.reasoning_lat_sum / self.reasoning_lat_count if self.reasoning_lat_count else None

    @property
    def avg_sql_init_lat(self) -> Optional[float]:
        return self.sql_init_lat_sum / self.sql_init_lat_count if self.sql_init_lat_count else None

    @property
    def avg_sql_corr_lat(self) -> Optional[float]:
        return self.sql_corr_lat_sum / self.sql_corr_lat_count if self.sql_corr_lat_count else None

    @property
    def avg_sql_gen_lat(self) -> Optional[float]:
        return self.sql_gen_lat_sum / self.sql_gen_lat_count if self.sql_gen_lat_count else None

    @property
    def avg_splade_candidates(self) -> float:
        return self.splade_cand_sum / self.n if self.n else 0.0

    @property
    def avg_splade_recall(self) -> Optional[float]:
        return self.col_recall_sum / self.col_recall_count if self.col_recall_count else None

    def macro_prefix_f1(self, prefix: str) -> Tuple[float, int, int]:
        s = {"TABLE": (self.table_f1_sum, self.table_present_cnt, self.table_exact_cnt),
             "SEL": (self.sel_f1_sum, self.sel_present_cnt, self.sel_exact_cnt),
             "JOINON": (self.joinon_f1_sum, self.joinon_present_cnt, self.joinon_exact_cnt),
             "WHERE": (self.where_f1_sum, self.where_present_cnt, self.where_exact_cnt),
             "GROUP": (self.group_f1_sum, self.group_present_cnt, self.group_exact_cnt),
             "ORDER": (self.order_f1_sum, self.order_present_cnt, self.order_exact_cnt),
             "LIMIT": (self.limit_f1_sum, self.limit_present_cnt, self.limit_exact_cnt)}.get(prefix, (0.0, 0, 0))
        return (s[0] / s[1] if s[1] > 0 else 0.0), s[1], s[2]


def _pct(v: Optional[float]) -> str:
    return f"{v*100:.2f}%" if v is not None else "N/A"

def _fmt(v: Optional[float], dec: int = 4) -> str:
    return f"{v:.{dec}f}" if v is not None else "N/A"

def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


# =============================================================================
# Violation type classifier
# =============================================================================

def classify_violation(v: str) -> str:
    vl = v.lower()
    if "unknown tables" in vl:          return "unknown_table"
    if "unknown qualified" in vl:       return "unknown_qualified_column"
    if "unknown unqualified" in vl:     return "unknown_unqualified_column"
    if "parameterized" in vl:           return "parameterized_sql"
    if "parse error" in vl:             return "sql_parse_error"
    if "empty" in vl:                   return "empty_sql"
    return "other"


# =============================================================================
# Report writer
# =============================================================================

def _box(title: str, width: int = 70) -> str:
    line = "=" * width
    return f"{line}\n  {title}\n{line}"

def _section(title: str, width: int = 70) -> str:
    line = "-" * width
    return f"{line}\n  {title}\n{line}"


def write_report(
    f,
    *,
    results_by_mode: Dict[str, List[TestResult]],
    modes_present: List[str],
    ex_available: bool,
    report_timestamp: str,
    skip_header: bool = False,
) -> None:

    # Collect all unique difficulties in order
    diff_order = ["Easy", "Medium", "Hard", "Extra (Nested Query)", "Unknown"]

    if not skip_header:
        f.write(_box("Q1 Journal Evaluation Report") + "\n")
        f.write(f"Generated : {report_timestamp}\n")
        f.write(f"Modes     : {', '.join(modes_present)}\n\n")

    # ── SECTION 1: Aggregate Overview per Mode ──────────────────────────────
    f.write(_box("SECTION 1 — Aggregate Overview per Mode") + "\n\n")

    for mode in modes_present:
        results = results_by_mode.get(mode, [])
        agg = AggStats()
        for r in results:
            agg.add(r)

        f.write(_section(f"Mode: {mode.upper()}") + "\n")
        f.write(f"  Total tests            : {agg.n}\n")
        f.write(f"  Avg Inference Time (s) : {_fmt(agg.avg_runtime, 4)}\n\n")

        f.write(f"  ── Exact Set Match (EM) ──\n")
        f.write(f"    EM Rate   : {_pct(agg.em_rate)}  ({agg.em_hits}/{agg.n})\n\n")

        if ex_available:
            f.write(f"  ── Execution Accuracy (EX) ──\n")
            f.write(f"    EX Rate   : {_pct(agg.ex_rate)}  ({agg.ex_hits}/{agg.ex_total} evaluated)\n")
            f.write(f"    EX Errors : {agg.ex_errors}\n\n")

        f.write(f"  ── Component Matching (Micro) ──\n")
        f.write(f"    Precision : {agg.micro_precision:.4f}\n")
        f.write(f"    Recall    : {agg.micro_recall:.4f}\n")
        f.write(f"    F1        : {agg.micro_f1:.4f}\n")
        f.write(f"    TP={agg.tp_total}, FP={agg.fp_total}, FN={agg.fn_total}\n\n")

        f.write(f"  ── Component F1 per SQL Clause (Macro Avg) ──\n")
        for pfx in COMPONENT_PREFIXES:
            f1_score, n_cnt, exact_cnt = agg.macro_prefix_f1(pfx)
            if n_cnt > 0:
                f.write(f"    {pfx:<8}: {f1_score:.4f}  ({exact_cnt}/{n_cnt})\n")
            else:
                f.write(f"    {pfx:<8}: N/A\n")
        f.write("\n")

        f.write(f"  ── Schema Validity ──\n")
        f.write(f"    Rate   : {agg.schema_rate:.4f}  ({agg.schema_valid_total}/{agg.n} valid)\n\n")
        f.write("\n")

    # ── SECTION 2: Ablation Comparison Table ────────────────────────────────
    f.write(_box("SECTION 2 — Ablation Comparison Table") + "\n\n")
    header = f"{'Metric':<40}" + "".join(f"{m:<18}" for m in modes_present)
    f.write(header + "\n")
    f.write("-" * (40 + 18 * len(modes_present)) + "\n")

    agg_by_mode: Dict[str, AggStats] = {}
    for mode in modes_present:
        agg = AggStats()
        for r in results_by_mode.get(mode, []):
            agg.add(r)
        agg_by_mode[mode] = agg

    metrics = [
        ("EX Rate (Execution Accuracy)",     lambda a: _pct(a.ex_rate)),
        ("EM Rate (Exact Set Match)",        lambda a: _pct(a.em_rate)),
        ("Component F1 (Micro)",              lambda a: f"{a.micro_f1:.4f}"),
        ("Component Precision (Micro)",       lambda a: f"{a.micro_precision:.4f}"),
        ("Component Recall (Micro)",          lambda a: f"{a.micro_recall:.4f}"),
        ("Schema Validity Rate",              lambda a: _pct(a.schema_rate)),
        ("Avg Inference Time (s)",            lambda a: _fmt(a.avg_runtime, 3)),
        ("TABLE F1 (Macro Avg)",              lambda a: f"{a.macro_prefix_f1('TABLE')[0]:.4f} ({a.macro_prefix_f1('TABLE')[2]}/{a.macro_prefix_f1('TABLE')[1]})" if a.macro_prefix_f1('TABLE')[1] > 0 else "N/A"),
        ("SEL F1 (Macro Avg)",                lambda a: f"{a.macro_prefix_f1('SEL')[0]:.4f} ({a.macro_prefix_f1('SEL')[2]}/{a.macro_prefix_f1('SEL')[1]})" if a.macro_prefix_f1('SEL')[1] > 0 else "N/A"),
        ("JOINON F1 (Macro Avg)",             lambda a: f"{a.macro_prefix_f1('JOINON')[0]:.4f} ({a.macro_prefix_f1('JOINON')[2]}/{a.macro_prefix_f1('JOINON')[1]})" if a.macro_prefix_f1('JOINON')[1] > 0 else "N/A"),
        ("WHERE F1 (Macro Avg)",              lambda a: f"{a.macro_prefix_f1('WHERE')[0]:.4f} ({a.macro_prefix_f1('WHERE')[2]}/{a.macro_prefix_f1('WHERE')[1]})" if a.macro_prefix_f1('WHERE')[1] > 0 else "N/A"),
        ("GROUP F1 (Macro Avg)",              lambda a: f"{a.macro_prefix_f1('GROUP')[0]:.4f} ({a.macro_prefix_f1('GROUP')[2]}/{a.macro_prefix_f1('GROUP')[1]})" if a.macro_prefix_f1('GROUP')[1] > 0 else "N/A"),
        ("ORDER F1 (Macro Avg)",              lambda a: f"{a.macro_prefix_f1('ORDER')[0]:.4f} ({a.macro_prefix_f1('ORDER')[2]}/{a.macro_prefix_f1('ORDER')[1]})" if a.macro_prefix_f1('ORDER')[1] > 0 else "N/A"),
        ("LIMIT F1 (Macro Avg)",              lambda a: f"{a.macro_prefix_f1('LIMIT')[0]:.4f} ({a.macro_prefix_f1('LIMIT')[2]}/{a.macro_prefix_f1('LIMIT')[1]})" if a.macro_prefix_f1('LIMIT')[1] > 0 else "N/A"),
    ]
    for label, fn in metrics:
        row = f"{label:<40}" + "".join(f"{fn(agg_by_mode.get(m, AggStats())):<18}" for m in modes_present)
        f.write(row + "\n")
    f.write("\n")

    # ── SECTION 3: Per Difficulty Level ─────────────────────────────────────
    f.write(_box("SECTION 3 — Per Difficulty Level") + "\n\n")
    for mode in modes_present:
        f.write(_section(f"Mode: {mode.upper()}") + "\n")
        by_diff: Dict[str, AggStats] = defaultdict(AggStats)
        for r in results_by_mode.get(mode, []):
            by_diff[r.difficulty_type].add(r)

        for diff in diff_order:
            agg = by_diff.get(diff)
            if agg is None or agg.n == 0:
                continue
            f.write(f"\n  [{diff}]  n={agg.n}\n")
            f.write(f"    Component F1  : {agg.micro_f1:.4f}  (P={agg.micro_precision:.4f}, R={agg.micro_recall:.4f})\n")
            f.write(f"    EM Rate       : {_pct(agg.em_rate)}  ({agg.em_hits}/{agg.n})\n")
            f.write(f"    Schema Valid  : {_pct(agg.schema_rate)}\n")
            f.write(f"    Avg Time      : {_fmt(agg.avg_runtime, 3)}s\n")
            if ex_available:
                f.write(f"    EX Rate       : {_pct(agg.ex_rate)}  ({agg.ex_hits}/{agg.ex_total})\n")
        f.write("\n")

    # ── SECTION 4: JOIN vs No-JOIN breakdown ────────────────────────────────
    f.write(_box("SECTION 4 — JOIN vs No-JOIN Breakdown") + "\n\n")
    for mode in modes_present:
        f.write(_section(f"Mode: {mode.upper()}") + "\n")
        join_agg   = AggStats()
        nojoin_agg = AggStats()
        nested_agg = AggStats()
        for r in results_by_mode.get(mode, []):
            if r.gold_is_join:
                join_agg.add(r)
            else:
                nojoin_agg.add(r)
            if r.gold_is_subquery:
                nested_agg.add(r)

        for label, agg in [("No JOIN", nojoin_agg), ("JOIN", join_agg), ("Subquery (Nested)", nested_agg)]:
            f.write(f"\n  [{label}]  n={agg.n}\n")
            f.write(f"    F1     : {agg.micro_f1:.4f}  (P={agg.micro_precision:.4f}, R={agg.micro_recall:.4f})\n")
            f.write(f"    EM     : {_pct(agg.em_rate)}  ({agg.em_hits}/{agg.n})\n")
            if ex_available:
                f.write(f"    EX     : {_pct(agg.ex_rate)}  ({agg.ex_hits}/{agg.ex_total})\n")
            f.write(f"    Schema : {_pct(agg.schema_rate)}\n")
        f.write("\n")

    # ── SECTION 5: Component F1 Breakdown per Difficulty × Mode ─────────────
    f.write(_box("SECTION 5 — Component F1 per SQL Clause × Difficulty × Mode") + "\n\n")
    for pfx in COMPONENT_PREFIXES:
        f.write(f"  [{pfx}]\n")
        header2 = f"  {'Difficulty':<28}" + "".join(f"{m:<18}" for m in modes_present)
        f.write(header2 + "\n")
        f.write("  " + "-" * (28 + 18 * len(modes_present)) + "\n")
        for diff in diff_order:
            row2 = f"  {diff:<28}"
            for mode in modes_present:
                by_diff2 = defaultdict(AggStats)
                for r in results_by_mode.get(mode, []):
                    by_diff2[r.difficulty_type].add(r)
                agg = by_diff2.get(diff, AggStats())
                f1_val, n_cnt, exact_cnt = agg.macro_prefix_f1(pfx)
                if n_cnt > 0:
                    row2 += f"{f1_val:<18.4f}"
                else:
                    row2 += f"{'N/A':<18}"
            f.write(row2 + "\n")
        f.write("\n")

    # ── SECTION 6: Error Analysis ────────────────────────────────────────────
    f.write(_box("SECTION 6 — Error Analysis (Schema Violations)") + "\n\n")
    for mode in modes_present:
        f.write(_section(f"Mode: {mode.upper()}") + "\n")
        viol_counter: Dict[str, int] = defaultdict(int)
        runner_errors = 0
        for r in results_by_mode.get(mode, []):
            if r.runner_error:
                runner_errors += 1
            for v in r.schema_violations:
                viol_counter[classify_violation(v)] += 1
        f.write(f"  Runner errors (inference failed)  : {runner_errors}\n")
        f.write(f"  Schema violation distribution:\n")
        for vtype, cnt in sorted(viol_counter.items(), key=lambda x: -x[1]):
            f.write(f"    {vtype:<40}: {cnt}\n")
        f.write("\n")

    # ── SECTION 7: Error Root Cause Distribution (Deep Analysis) ───────────
    f.write(_box("SECTION 7 — Error Root Cause Distribution (Deep Analysis)") + "\n\n")
    for mode in modes_present:
        f.write(_section(f"Mode: {mode.upper()}") + "\n")
        cause_counter: Dict[str, int] = defaultdict(int)
        failed_count = 0
        for r in results_by_mode.get(mode, []):
            if r.execution_match is False or r.f1 < 1.0:
                failed_count += 1
                causes = analyze_root_causes(r)
                if causes:
                    for c in causes:
                        m = re.match(r"^\[(.*?)\]", c)
                        if m:
                            cause_counter[m.group(1)] += 1
                        else:
                            cause_counter[c] += 1
        
        f.write(f"  Total imperfect queries (EX=FAIL or F1<1.0): {failed_count}\n")
        if cause_counter:
            for cause, cnt in sorted(cause_counter.items(), key=lambda x: -x[1]):
                if cause == "CORRECT": continue
                f.write(f"    {cause:<35}: {cnt}\n")
        else:
            f.write("    No identified root causes.\n")
        f.write("\n")

    # ── SECTION 8: EX Failure Pattern Analysis ─────────────────────
    if ex_available:
        f.write(_box("SECTION 8 — EX Failure Pattern Analysis") + "\n\n")
        for mode in modes_present:
            failed_join    = [r for r in results_by_mode.get(mode, []) if r.execution_match is False and r.gold_is_join]
            failed_nojoin  = [r for r in results_by_mode.get(mode, []) if r.execution_match is False and not r.gold_is_join]
            failed_nested  = [r for r in results_by_mode.get(mode, []) if r.execution_match is False and r.gold_is_subquery]
            failed_schema  = [r for r in results_by_mode.get(mode, []) if r.execution_match is False and r.schema_valid == 0]

            f.write(f"  [{mode.upper()}]\n")
            f.write(f"    EX=0 with JOIN query      : {len(failed_join)}\n")
            f.write(f"    EX=0 without JOIN         : {len(failed_nojoin)}\n")
            f.write(f"    EX=0 with Subquery        : {len(failed_nested)}\n")
            f.write(f"    EX=0 with Schema Invalid  : {len(failed_schema)}\n\n")


    # ── SECTION 9: Latency Breakdown Analysis ────────
    f.write(_box("SECTION 9 — Latency Breakdown Analysis") + "\n\n")
    f.write("  Avg latency per pipeline stage (detik), broken down by mode and difficulty.\n\n")
    for mode in modes_present:
        f.write(_section(f"Mode: {mode.upper()}") + "\n")
        agg_all = AggStats()
        by_diff_lat: Dict[str, AggStats] = defaultdict(AggStats)
        for r in results_by_mode.get(mode, []):
            agg_all.add(r)
            by_diff_lat[r.difficulty_type].add(r)

        hdr = f"  {'Stage':<30} {'Avg (s)':>10} {'Total (s)':>12}\n"
        sep_l = "  " + "-" * 54 + "\n"
        f.write(hdr + sep_l)
        stages = [
            ("SPLADE Retrieval",     agg_all.avg_splade_lat,     agg_all.splade_lat_sum),
            ("CoT Reasoning",        agg_all.avg_reasoning_lat,  agg_all.reasoning_lat_sum),
            ("SQL Generation",       agg_all.avg_sql_gen_lat,    agg_all.sql_gen_lat_sum),
            ("TOTAL (end-to-end)",   agg_all.avg_runtime,        agg_all.rt_total),
        ]
        for label, avg_v, total_v in stages:
            avg_s  = f"{avg_v:.3f}" if avg_v is not None else "N/A"
            tot_s  = f"{total_v:.1f}" if total_v else "N/A"
            f.write(f"  {label:<30} {avg_s:>10} {tot_s:>12}\n")
        f.write("\n")

        # Breakdown per difficulty
        f.write(f"  {'Difficulty':<28} {'Avg Total(s)':>14} {'Avg SPLADE(s)':>14} {'Avg Reason(s)':>14} {'Avg SQL(s)':>12}\n")
        f.write("  " + "-" * 84 + "\n")
        for diff in ["Easy", "Medium", "Hard", "Extra (Nested Query)"]:
            da = by_diff_lat.get(diff)
            if da is None or da.n == 0:
                continue
            f.write(f"  {diff:<28}"
                    f" {_fmt(da.avg_runtime, 2):>14}"
                    f" {_fmt(da.avg_splade_lat, 2):>14}"
                    f" {_fmt(da.avg_reasoning_lat, 2):>14}"
                    f" {_fmt(da.avg_sql_gen_lat, 2):>12}\n")
        f.write("\n")

    # ── SECTION 10: SPLADE Retrieval Quality ──────────────────────────────────
    f.write(_box("SECTION 10 — SPLADE Retrieval Quality") + "\n\n")
    f.write("  Mengukur kualitas schema retrieval: apakah tabel dan kolom yang dibutuhkan\n")
    f.write("  berhasil diambil oleh SPLADE sebelum SQL generation.\n\n")
    for mode in modes_present:
        f.write(_section(f"Mode: {mode.upper()}") + "\n")
        agg_all = AggStats()
        by_diff_r: Dict[str, AggStats] = defaultdict(AggStats)
        for r in results_by_mode.get(mode, []):
            agg_all.add(r)
            by_diff_r[r.difficulty_type].add(r)

        has_splade = mode.lower() in MODES_WITH_SPLADE
        if not has_splade:
            f.write("  [CATATAN] Mode ini TIDAK menggunakan SPLADE retrieval.\n")
            f.write("  Full schema digunakan (semua tabel & kolom tersedia untuk SQL generation).\n")
            f.write(f"  Avg Schema Columns Used     : {agg_all.avg_splade_candidates:.1f} (full schema — bukan SPLADE)\n")
            f.write(f"  Avg Column Coverage@K       : {_fmt(agg_all.avg_splade_recall, 4)} — full schema always covers all columns\n\n")
        else:
            f.write(f"  Avg SPLADE Candidate Count  : {agg_all.avg_splade_candidates:.1f}\n")
            f.write(f"  Avg Column Recall@K         : {_fmt(agg_all.avg_splade_recall, 4)}\n\n")

            f.write(f"  {'Difficulty':<28} {'Col Recall@K':>14} {'Avg Candidates':>16}\n")
            f.write("  " + "-" * 60 + "\n")
            for diff in ["Easy", "Medium", "Hard", "Extra (Nested Query)"]:
                da = by_diff_r.get(diff)
                if da is None or da.n == 0:
                    continue
                f.write(f"  {diff:<28}"
                        f" {_fmt(da.avg_splade_recall, 4):>14}"
                        f" {da.avg_splade_candidates:>16.1f}\n")
            f.write("\n")

    # ── Section 12: Statistical Significance Test (McNemar's Test) ───────────
    if len(modes_present) > 1:
        import math
        f.write(_box("SECTION 12 — Statistical Significance Test (McNemar's Test & Latency)") + "\n\n")
        f.write("  Menguji signifikansi statistik perbedaan performa antar-konfigurasi (ablation pairs)\n")
        f.write("  menggunakan Uji McNemar (exact binomial test) pada metrik EX (Execution Accuracy)\n")
        f.write("  dan EM (Exact Set Match). Tingkat signifikansi statistik: alpha = 0.05.\n\n")

        def _calc_mcnemar_eval(mode_a: str, mode_b: str, metric_attr: str):
            res_a = {r.test_id: r for r in results_by_mode.get(mode_a, [])}
            res_b = {r.test_id: r for r in results_by_mode.get(mode_b, [])}
            c_ids = sorted(set(res_a.keys()).intersection(set(res_b.keys())))
            if not c_ids:
                return 0, 0, 0, 0, 1.0, 0.0
            def _val(r):
                if metric_attr == "ex":
                    return bool(r.execution_match)
                elif metric_attr == "em":
                    return bool(r.exact_match)
                return False
            n11 = sum(1 for tid in c_ids if _val(res_a[tid]) and _val(res_b[tid]))
            n10 = sum(1 for tid in c_ids if _val(res_a[tid]) and not _val(res_b[tid]))
            n01 = sum(1 for tid in c_ids if not _val(res_a[tid]) and _val(res_b[tid]))
            n00 = sum(1 for tid in c_ids if not _val(res_a[tid]) and not _val(res_b[tid]))
            n_disc = n10 + n01
            k = min(n10, n01)
            if n_disc == 0:
                pval = 1.0
            else:
                pval = 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0 ** n_disc)
                pval = min(1.0, pval)
            return n11, n10, n01, n00, pval, float(k)

        pair_defs = [
            ("qd_splade", "baseline", "QD + SPLADE (Full Pipeline)", "Baseline"),
            ("only_splade", "baseline", "SPLADE Only", "Baseline"),
            ("only_qd", "baseline", "CoT Only", "Baseline"),
            ("qd_splade", "only_splade", "QD + SPLADE", "SPLADE Only (Dampak CoT)"),
            ("qd_splade", "only_qd", "QD + SPLADE", "CoT Only (Dampak SPLADE)"),
            ("only_splade", "only_qd", "SPLADE Only", "CoT Only"),
        ]

        # 12.1 Execution Accuracy
        f.write("  ── 1. Uji McNemar — Execution Accuracy (EX) ──\n\n")
        for m_b, m_a, label_b, label_a in pair_defs:
            if m_a not in results_by_mode or m_b not in results_by_mode:
                continue
            n11, n10, n01, n00, pval, stat = _calc_mcnemar_eval(m_a, m_b, "ex")
            f.write(f"  [{label_b.upper()} vs {label_a.upper()}]\n")
            f.write(f"    - Sama-sama Benar (n11)                 : {n11}\n")
            f.write(f"    - Sama-sama Salah (n00)                 : {n00}\n")
            f.write(f"    - {label_a} Benar, {label_b} Salah (n10/Regresi)  : {n10}\n")
            f.write(f"    - {label_a} Salah, {label_b} Benar (n01/Perbaikan): {n01}\n")
            f.write(f"    >> P-Value   : {pval:.4f}\n")
            f.write(f"    >> Statistic : {stat:.1f}\n")
            if pval < 0.05:
                f.write("    >> KESIMPULAN: Perubahan performa SIGNIFIKAN (p < 0.05).\n\n")
            else:
                f.write("    >> KESIMPULAN: Perubahan performa TIDAK SIGNIFIKAN (p >= 0.05).\n\n")

        # 12.2 Exact Set Match
        f.write("  ── 2. Uji McNemar — Exact Set Match (EM) ──\n\n")
        for m_b, m_a, label_b, label_a in pair_defs:
            if m_a not in results_by_mode or m_b not in results_by_mode:
                continue
            n11, n10, n01, n00, pval, stat = _calc_mcnemar_eval(m_a, m_b, "em")
            f.write(f"  [{label_b.upper()} vs {label_a.upper()}]\n")
            f.write(f"    - Sama-sama Benar (n11)                 : {n11}\n")
            f.write(f"    - Sama-sama Salah (n00)                 : {n00}\n")
            f.write(f"    - {label_a} Benar, {label_b} Salah (n10/Regresi)  : {n10}\n")
            f.write(f"    - {label_a} Salah, {label_b} Benar (n01/Perbaikan): {n01}\n")
            f.write(f"    >> P-Value   : {pval:.4f}\n")
            f.write(f"    >> Statistic : {stat:.1f}\n")
            if pval < 0.05:
                f.write("    >> KESIMPULAN: Perubahan performa SIGNIFIKAN (p < 0.05).\n\n")
            else:
                f.write("    >> KESIMPULAN: Perubahan performa TIDAK SIGNIFIKAN (p >= 0.05).\n\n")

        # 12.3 Summary Matrix
        f.write("  ── 3. Matriks Ringkasan Uji Signifikansi (Summary Table) ──\n\n")
        header = f"  {'Pair Comparison':<36} | {'Metrik':<6} | {'n11':<5} | {'n00':<5} | {'n10':<5} | {'n01':<5} | {'p-value':<8} | {'Signifikan?'}"
        f.write(header + "\n")
        f.write("  " + "-" * len(header) + "\n")
        for m_b, m_a, label_b, label_a in pair_defs:
            if m_a not in results_by_mode or m_b not in results_by_mode:
                continue
            for met in ("ex", "em"):
                n11, n10, n01, n00, pval, stat = _calc_mcnemar_eval(m_a, m_b, met)
                sig_txt = "Ya (p<0.05)" if pval < 0.05 else "Tidak (p>=0.05)"
                comp_lbl = f"{m_b} vs {m_a}"
                f.write(f"  {comp_lbl:<36} | {met.upper():<6} | {n11:<5} | {n00:<5} | {n10:<5} | {n01:<5} | {pval:<8.4f} | {sig_txt}\n")
        f.write("\n")

    # =============================================================================
# CSV writers
# =============================================================================

DETAIL_COLS = [
    # Identitas
    "test_id", "mode", "difficulty_type", "question", "gold_sql", "pred_sql",
    # Component matching
    "precision", "recall", "f1", "exact_match", "tp", "fp", "fn",
    "table_f1", "sel_f1", "joinon_f1", "where_f1", "group_f1", "order_f1", "limit_f1",
    # Gold SQL characteristics
    "gold_is_join", "gold_is_subquery", "gold_has_agg",
    # Execution Accuracy
    "execution_match", "execution_error", "pred_sql_exec_ok", "gold_sql_exec_ok",
    # Schema Validity
    "schema_valid", "schema_violations_str", 
    # Latency
    "runtime_s", "splade_latency_s", "reasoning_latency_s",
    "sql_gen_initial_latency_s", "sql_gen_correction_latency_s", "sql_gen_latency_s",
    # SPLADE Retrieval Quality
    "splade_candidate_count", "splade_recall",
    # CoT Reasoning flags
    
    
    # SQL Self-Correction
    
    # Error
    "runner_error",
]


def write_detail_csv(path: Path, all_results: List[TestResult]) -> None:
    def _b(v: Optional[bool]) -> str:
        return "" if v is None else ("1" if v else "0")
    def _f(v: Optional[float], dec: int = 4) -> str:
        return "" if v is None else str(round(v, dec))

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(DETAIL_COLS)
        for r in sorted(all_results, key=lambda x: (x.mode, x.test_id)):
            ex = _b(r.execution_match)
            w.writerow([
                # Identitas
                r.test_id, r.mode, r.difficulty_type,
                _one_line(r.question), _one_line(r.gold_sql), _one_line(r.pred_sql),
                # Component matching
                round(r.precision, 4), round(r.recall, 4), round(r.f1, 4),
                1 if r.exact_match else 0,
                r.tp, r.fp, r.fn,
                round(r.table_f1, 4), round(r.sel_f1, 4), round(r.joinon_f1, 4),
                round(r.where_f1, 4), round(r.group_f1, 4), round(r.order_f1, 4),
                round(r.limit_f1, 4),
                # Gold SQL characteristics
                1 if r.gold_is_join else 0,
                1 if r.gold_is_subquery else 0,
                1 if r.gold_has_agg else 0,
                # Execution Accuracy
                ex,
                _one_line(str(r.execution_error)) if r.execution_error else "",
                _b(r.pred_sql_exec_ok), _b(r.gold_sql_exec_ok),
                # Schema Validity
                r.schema_valid,
                " | ".join(r.schema_violations),
                # Latency
                _f(r.runtime_s, 3),
                _f(r.splade_latency_s, 4),
                _f(r.reasoning_latency_s, 4),
                _f(r.sql_gen_initial_latency_s, 4),
                _f(r.sql_gen_correction_latency_s, 4),
                _f(r.sql_gen_latency_s, 4),
                # SPLADE Retrieval Quality
                r.splade_candidate_count,
                _f(r.splade_recall, 4),
                # CoT Reasoning flags
                # Error
                _one_line(str(r.runner_error)) if r.runner_error else "",
            ])



# =============================================================================
# Per-Test Detail Report (file terpisah)
# =============================================================================

def write_per_test_report(
    path: Path,
    *,
    results: List["TestResult"],
    mode: str,
    report_timestamp: str,
) -> None:
    """
    Tulis per-test detail ke file tersendiri:
      evaluasi_q1_{mode}_per_test.txt
    Menampilkan setiap test beserta semua signal:
    latency, SPLADE, CoT flags, self-correction.
    """
    SEP = "=" * 72
    sep = "-" * 72
    sorted_results = sorted(results, key=lambda r: r.test_id)
    with path.open("w", encoding="utf-8") as f:
        f.write(SEP + "\n")
        f.write(f"  PER-TEST DETAILS — MODE: {mode.upper()}\n")
        f.write(f"  Generated : {report_timestamp}\n")
        f.write(f"  Total     : {len(sorted_results)} tests\n")
        f.write(SEP + "\n\n")

        for r in sorted_results:
            ex_txt = "N/A" if r.execution_match is None else ("PASS" if r.execution_match else "FAIL")
            status = "✓" if r.execution_match is True else ("✗" if r.execution_match is False else "?")
            f.write(f"[{status}] TEST {r.test_id:02d}  [{r.difficulty_type}]\n")
            f.write(sep + "\n")
            f.write(f"  question    : {_one_line(r.question)}\n")
            f.write(f"  gold_sql    : {_one_line(r.gold_sql)}\n")
            f.write(f"  pred_sql    : {_one_line(r.pred_sql)}\n")
            f.write("\n")
            # Scores
            f.write(f"  SCORE       : EX={ex_txt} | EM={'PASS' if r.exact_match else 'FAIL'} | F1={r.f1:.4f} | P={r.precision:.4f} | R={r.recall:.4f}\n")
            f.write(f"  COMPONENTS  : TP={r.tp}, FP={r.fp}, FN={r.fn}\n")
            f.write(f"  SCHEMA      : {'VALID' if r.schema_valid else 'INVALID'}")
            if r.schema_violations:
                f.write(f"  [{' | '.join(r.schema_violations)}]")
            f.write("\n")
            
            # Deep Root Causes
            causes = analyze_root_causes(r)
            if causes:
                f.write(f"\n  ROOT CAUSES (DEEP ANALYSIS)\n")
                for c in causes:
                    f.write(f"    [*] {c}\n")

            # Latency
            if r.runtime_s is not None:
                f.write(f"\n  LATENCY (s)\n")
                f.write(f"    Total             : {r.runtime_s:.3f}\n")
                if r.splade_latency_s is not None:
                    f.write(f"    SPLADE Retrieval  : {r.splade_latency_s:.3f}\n")
                if r.reasoning_latency_s is not None:
                    f.write(f"    CoT Reasoning     : {r.reasoning_latency_s:.3f}\n")
                if r.sql_gen_initial_latency_s is not None:
                    f.write(f"    SQL Gen (initial) : {r.sql_gen_initial_latency_s:.3f}\n")
                if r.sql_gen_correction_latency_s is not None and r.sql_gen_correction_latency_s > 0:
                    f.write(f"    SQL Gen (correct) : {r.sql_gen_correction_latency_s:.3f}\n")
                if r.sql_gen_latency_s is not None:
                    f.write(f"    SQL Gen (total)   : {r.sql_gen_latency_s:.3f}\n")
            # SPLADE
            if r.splade_candidate_count > 0:
                col_r   = f"{r.splade_recall:.4f}" if r.splade_recall is not None else "?"
                f.write(f"\n  SPLADE RETRIEVAL\n")
                f.write(f"    Candidates        : {r.splade_candidate_count}\n")
                f.write(f"    Col Recall@K      : {col_r}\n")
            # Errors
            if r.runner_error:
                f.write(f"\n  RUNNER ERROR      : {_one_line(r.runner_error)}\n")
            if r.execution_error:
                f.write(f"  EXEC ERROR        : {_one_line(str(r.execution_error))}\n")
            f.write("\n")

        f.write(SEP + "\n")
        f.write(f"  END OF PER-TEST REPORT — {mode.upper()} ({len(sorted_results)} tests)\n")
        f.write(SEP + "\n")


def write_summary_csv(path: Path, results_by_mode: Dict[str, List[TestResult]], modes: List[str]) -> None:
    diff_order = ["Easy", "Medium", "Hard", "Extra (Nested Query)", "Unknown", "ALL"]
    cols = ["mode", "difficulty", "n", "em_rate", "em_hits", "micro_f1", "micro_precision", "micro_recall",
            "ex_rate", "ex_hits", "ex_total", "ex_errors",
            "schema_rate", "avg_runtime_s",
            "table_f1", "sel_f1", "joinon_f1", "where_f1", "group_f1", "order_f1", "limit_f1"]

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for mode in modes:
            results = results_by_mode.get(mode, [])
            by_diff: Dict[str, AggStats] = defaultdict(AggStats)
            agg_all = AggStats()
            for r in results:
                by_diff[r.difficulty_type].add(r)
                agg_all.add(r)
            by_diff["ALL"] = agg_all

            for diff in diff_order:
                agg = by_diff.get(diff)
                if agg is None or agg.n == 0:
                    continue
                w.writerow([
                    mode, diff, agg.n,
                    round(agg.em_rate, 4), agg.em_hits,
                    round(agg.micro_f1, 4), round(agg.micro_precision, 4), round(agg.micro_recall, 4),
                    round(agg.ex_rate, 4) if agg.ex_rate is not None else "",
                    agg.ex_hits, agg.ex_total, agg.ex_errors,
                    round(agg.schema_rate, 4),
                    round(agg.avg_runtime, 3) if agg.avg_runtime is not None else "",
                    round(agg.macro_prefix_f1("TABLE")[0], 4),
                    round(agg.macro_prefix_f1("SEL")[0], 4),
                    round(agg.macro_prefix_f1("JOINON")[0], 4),
                    round(agg.macro_prefix_f1("WHERE")[0], 4),
                    round(agg.macro_prefix_f1("GROUP")[0], 4),
                    round(agg.macro_prefix_f1("ORDER")[0], 4),
                    round(agg.macro_prefix_f1("LIMIT")[0], 4),
                ])


def write_json_summary(path: Path, results_by_mode: Dict[str, List[TestResult]], modes: List[str]) -> None:
    diff_order = ["Easy", "Medium", "Hard", "Extra (Nested Query)", "Unknown"]
    out: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modes": modes,
        "by_mode": {},
    }

    for mode in modes:
        results = results_by_mode.get(mode, [])
        agg_all = AggStats()
        by_diff: Dict[str, AggStats] = defaultdict(AggStats)
        viol_counter: Dict[str, int] = defaultdict(int)

        for r in results:
            agg_all.add(r)
            by_diff[r.difficulty_type].add(r)
            for v in r.schema_violations:
                viol_counter[classify_violation(v)] += 1

        def _agg_dict(agg: AggStats) -> Dict[str, Any]:
            return {
                "n": agg.n,
                "em_rate": round(agg.em_rate, 4),
                "em_hits": agg.em_hits,
                "micro_f1": round(agg.micro_f1, 4),
                "micro_precision": round(agg.micro_precision, 4),
                "micro_recall": round(agg.micro_recall, 4),
                "tp": agg.tp_total, "fp": agg.fp_total, "fn": agg.fn_total,
                "ex_rate": round(agg.ex_rate, 4) if agg.ex_rate is not None else None,
                "ex_hits": agg.ex_hits, "ex_total": agg.ex_total, "ex_errors": agg.ex_errors,
                "schema_rate": round(agg.schema_rate, 4),
                "avg_runtime_s": round(agg.avg_runtime, 3) if agg.avg_runtime is not None else None,
                "component_f1": {
                    pfx: round(agg.macro_prefix_f1(pfx)[0], 4) for pfx in COMPONENT_PREFIXES
                },
                "component_n": {
                    pfx: agg.macro_prefix_f1(pfx)[1] for pfx in COMPONENT_PREFIXES
                },
                "component_exact": {
                    pfx: agg.macro_prefix_f1(pfx)[2] for pfx in COMPONENT_PREFIXES
                },
                "latency": {
                    "splade": round(agg.splade_lat_sum / agg.splade_lat_count if agg.splade_lat_count else 0.0, 3),
                    "reasoning": round(agg.reasoning_lat_sum / agg.reasoning_lat_count if agg.reasoning_lat_count else 0.0, 3),
                    "sql_init": round(agg.sql_init_lat_sum / agg.sql_init_lat_count if agg.sql_init_lat_count else 0.0, 3),
                    "sql_corr": round(agg.sql_corr_lat_sum / agg.sql_corr_lat_count if agg.sql_corr_lat_count else 0.0, 3),
                    "sql_gen_total": round(agg.sql_gen_lat_sum / agg.sql_gen_lat_count if agg.sql_gen_lat_count else 0.0, 3)
                },
                "decomp_parse_rate": round(agg.parse_rate, 4) if agg.parse_rate is not None else None,
                "col_recall": round(agg.col_recall_sum / agg.col_recall_count if agg.col_recall_count else 0.0, 4),
            }

        out["by_mode"][mode] = {
            "overall": _agg_dict(agg_all),
            "by_difficulty": {
                diff: _agg_dict(agg)
                for diff, agg in by_diff.items()
                if agg.n > 0
            },
            "schema_violation_distribution": dict(viol_counter),
        }

    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Q1 Journal Evaluator — comprehensive post-hoc evaluation of Text2SQL pipeline output",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Input sources
    parser.add_argument(
        "--in-dir", dest="in_dir", type=str, default=str(Q1_RESULTS_DIR),
        help="Direktori input saat menggunakan --all-modes (default: q1_results/).",
    )
    parser.add_argument(
        "--in", dest="inp", type=str, default="",
        help="Path to single JSONL input file (mode inferred from filename or --mode flag).",
    )
    parser.add_argument(
        "--all-modes", action="store_true",
        help=(
            "Evaluasi semua 4 mode ablation sekaligus:\n"
            "  qd_splade, only_qd, only_splade, baseline\n"
            "Membaca dari q1_results/{mode}/test_growntruth_type_{mode}.jsonl"
        ),
    )
    parser.add_argument(
        "--mode", type=str, default=None,
        help="Label mode eksperimen (dipakai saat --in disediakan).",
    )

    # Override paths per mode
    for m in MODE_ORDER:
        parser.add_argument(f"--{m.replace('_', '-')}-file", type=str, default="",
                            help=f"Path JSONL untuk mode {m}.")

    # Output
    parser.add_argument(
        "--out-dir", type=str,
        default=str(EVAL_DIR / "results"),
        help="Direktori utama untuk output (akan dibuatkan sub-folder per mode).",
    )
    parser.add_argument(
        "--deep-errors", action="store_true",
        help=(
            "Generate deep error analysis per-test untuk setiap mode.\n"
            "Output: <--out-dir>/<mode>/deep_error_analysis_<mode>.txt"
        ),
    )
    parser.add_argument(
        "--failures-only", action="store_true",
        help="Pada --deep-errors: hanya tulis test yang EX=0 atau F1<1.0.",
    )
    parser.add_argument(
        "--breakdown-dir", type=str,
        default=str(BREAKDOWN_DIR),
        help="Direktori breakdown files (default: test-growntruth/breakdown/).",
    )

    # PostgreSQL (Execution Accuracy)
    parser.add_argument("--pg-url", "--postgres-url", dest="pg_url", type=str, default="",
                        help="PostgreSQL connection URL.")
    parser.add_argument("--pg-host", type=str, default="")
    parser.add_argument("--pg-port", type=int, default=5432)
    parser.add_argument("--pg-user", type=str, default="")
    parser.add_argument("--pg-password", type=str, default="")
    parser.add_argument("--pg-database", type=str, default="llm_text_to_sql")
    parser.add_argument("--pg-schema", type=str, default="public")
    parser.add_argument(
        "--use-default-pg", action="store_true",
        help=(
            "Gunakan kredensial PostgreSQL default (sama dengan api_server.py):\n"
            "  host=localhost user=postgres pass=4umarbinabdulaziz db=llm_text_to_sql"
        ),
    )
    parser.add_argument(
        "--no-exec", action="store_true",
        help="Skip Execution Accuracy (EX) — berguna jika DB tidak tersedia.",
    )

    # Ground truth file (for type mapping)
    parser.add_argument(
        "--types", type=str,
        default=str(GROUNDTRUTH_DIR / "growntruth_type.txt"),
        help="Ground truth file untuk mapping difficulty type.",
    )

    parser.add_argument(
        "--single-record", type=str, default="",
        help="Single JSON record string from q1_evaluator for dynamic evaluation",
    )

    args = parser.parse_args()

    # ── Resolve PostgreSQL config ─────────────────────────────────────────────
    if args.use_default_pg:
        pg_cfg = {**DEFAULT_PG}
    else:
        pg_cfg = {
            "pg_url":  args.pg_url,
            "host":    args.pg_host or DEFAULT_PG["host"],
            "port":    args.pg_port,
            "user":    args.pg_user or DEFAULT_PG["user"],
            "password": args.pg_password or os.environ.get("PG_PASSWORD", DEFAULT_PG["password"]),
            "database": args.pg_database,
            "schema":   args.pg_schema,
        }

    use_ex = not args.no_exec and (
        args.use_default_pg
        or bool(args.pg_url)
        or bool(args.pg_host and args.pg_user)
    )

    # ── Resolve input files ───────────────────────────────────────────────────
    mode_files: Dict[str, Path] = {}

    if args.all_modes:
        in_dir = Path(args.in_dir)
        for m in MODE_ORDER:
            override = getattr(args, f"{m}_file", "")
            new_path = in_dir / m / f"test_growntruth_type_{m}.jsonl"
            if override:
                mode_files[m] = Path(override)
            elif new_path.exists():
                mode_files[m] = new_path
            elif MODE_JSONL[m].exists():
                mode_files[m] = MODE_JSONL[m]
            else:
                print(f"[WARN] File untuk mode '{m}' tidak ditemukan di {new_path} atau {MODE_JSONL[m]}")
    elif args.inp:
        mode_label = args.mode or Path(args.inp).stem.replace("test_growntruth_type_", "")
        mode_files[mode_label] = Path(args.inp)
    else:
        # Default: qd_splade only
        mode_files["qd_splade"] = MODE_JSONL["qd_splade"]
        if not mode_files["qd_splade"].exists():
            print(f"[ERROR] Default input tidak ditemukan: {mode_files['qd_splade']}")
            print("         Gunakan --in FILE atau --all-modes")
            return 1

    if args.single_record:
        # Evaluate single record dynamically
        try:
            db_schema = _load_db_schema(DB_SQL_PATH)
            
            ex_fn = None
            if use_ex:
                def single_ex_fn(*, pred_sql: str, gold_sql: str) -> Tuple[Optional[bool], Optional[str]]:
                    return try_ex_postgres(
                        pg_url=pg_cfg.get("pg_url", ""),
                        host=pg_cfg.get("host", "localhost"),
                        port=int(pg_cfg.get("port", 5432)),
                        user=pg_cfg.get("user", "postgres"),
                        password=pg_cfg.get("password", ""),
                        database=pg_cfg.get("database", "llm_text_to_sql"),
                        schema=pg_cfg.get("schema", "public"),
                        pred_sql=pred_sql,
                        gold_sql=gold_sql,
                    )
                ex_fn = single_ex_fn

            import json
            rec_dict = json.loads(args.single_record)
            result = evaluate_record(rec_dict, mode=rec_dict.get("mode", "qd_splade"), db_schema=db_schema, ex_fn=ex_fn)
            
            # Print only JSON to stdout
            import sys
            import dataclasses
            original_stdout = sys.stdout
            sys.stdout = sys.stderr
            original_stdout.write(json.dumps(dataclasses.asdict(result), ensure_ascii=False) + "\n")
            original_stdout.flush()
            return 0
        except Exception as e:
            import sys
            import json
            original_stdout = sys.stdout if 'original_stdout' not in locals() else original_stdout
            sys.stdout = sys.stderr
            original_stdout.write(json.dumps({"error": str(e)}, ensure_ascii=False) + "\n")
            original_stdout.flush()
            return 1

    if not mode_files:
        print("[ERROR] Tidak ada input file yang ditemukan.")
        return 1

    modes_present = [m for m in MODE_ORDER if m in mode_files] + [m for m in mode_files if m not in MODE_ORDER]
    modes_present = list(dict.fromkeys(modes_present))  # deduplicate, keep order

    # ── Load schema ───────────────────────────────────────────────────────────
    db_schema = _load_db_schema(DB_SQL_PATH)
    if not db_schema:
        print(f"[WARN] db.sql schema not found at {DB_SQL_PATH}. Schema validation will be skipped.")

    # ── Build ex_fn ───────────────────────────────────────────────────────────
    ex_fn = None
    if use_ex:
        def ex_fn(*, pred_sql: str, gold_sql: str) -> Tuple[Optional[bool], Optional[str]]:
            return try_ex_postgres(
                pg_url=pg_cfg.get("pg_url", ""),
                host=pg_cfg.get("host", "localhost"),
                port=int(pg_cfg.get("port", 5432)),
                user=pg_cfg.get("user", "postgres"),
                password=pg_cfg.get("password", ""),
                database=pg_cfg.get("database", "llm_text_to_sql"),
                schema=pg_cfg.get("schema", "public"),
                pred_sql=pred_sql,
                gold_sql=gold_sql,
            )
        # Test connectivity
        test_val, test_err = try_ex_postgres(
            **{k: v for k, v in pg_cfg.items()},
            pred_sql="SELECT 1 AS ping", gold_sql="SELECT 1 AS ping"
        )
        if test_err and "PostgreSQL" in test_err:
            print(f"[DB] PostgreSQL tidak tersedia: {test_err}")
            print("[DB] Melanjutkan tanpa EX (gunakan --no-exec untuk suppress)")
            ex_fn = None
            use_ex = False
        else:
            print(f"[DB] PostgreSQL terhubung: {pg_cfg.get('database')}@{pg_cfg.get('host')}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    results_by_mode: Dict[str, List[TestResult]] = {}
    total_records = 0

    for mode, fpath in mode_files.items():
        if not fpath.exists():
            print(f"[WARN] File tidak ada: {fpath}. Skipping mode {mode}.")
            continue
        print(f"[EVAL] Mode={mode} <- {fpath.name}")
        records = list(iter_records(fpath))
        print(f"       {len(records)} records ditemukan")
        mode_results: List[TestResult] = []
        for rec in records:
            r = evaluate_record(rec, mode=mode, db_schema=db_schema, ex_fn=ex_fn)
            mode_results.append(r)
            total_records += 1
        results_by_mode[mode] = mode_results

    if any(r.execution_match is not None for m_res in results_by_mode.values() for r in m_res):
        use_ex = True

    if total_records == 0:
        print("[ERROR] Tidak ada record yang berhasil dibaca.")
        return 1

    print(f"\n[EVAL] Total records dievaluasi: {total_records}")

    # ── Write outputs ─────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_dir = Path(args.out_dir)
    summary_dir = out_dir / "01_summary"
    detail_dir  = out_dir / "02_detail_per_query"
    by_mode_dir = out_dir / "05_by_mode"
    for _d in (out_dir, summary_dir, detail_dir, by_mode_dir):
        _d.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[OUT] Generating reports into: {out_dir}")

    # --- Ablation Comparison Table (Combined, urut Baseline | SPLADE | QD | QD + SPLADE) ---
    ablation_path = summary_dir / "ablation_comparison.txt"
    disp_names = {"baseline": "Baseline", "only_splade": "SPLADE", "only_qd": "QD", "qd_splade": "QD + SPLADE"}
    ordered_modes = [m for m in ["baseline", "only_splade", "only_qd", "qd_splade"] if m in results_by_mode]
    for m in modes_present:
        if m not in ordered_modes:
            ordered_modes.append(m)

    agg_by_mode: Dict[str, AggStats] = {}
    exec_ok_by_mode: Dict[str, str] = {}
    for mode in ordered_modes:
        agg = AggStats()
        m_recs = results_by_mode.get(mode, [])
        for r in m_recs:
            agg.add(r)
        agg_by_mode[mode] = agg
        exec_known = [r for r in m_recs if r.pred_sql_exec_ok is not None]
        if exec_known:
            n_ok = sum(1 for r in exec_known if r.pred_sql_exec_ok)
            exec_ok_by_mode[mode] = f"{n_ok / len(exec_known) * 100:.2f}% ({n_ok}/{len(exec_known)})"
        else:
            exec_ok_by_mode[mode] = "N/A"

    main_rows = [
        ["Execution Accuracy (EX)",      *[_pct(agg_by_mode[m].ex_rate) for m in ordered_modes]],
        ["Exact Set Match (EM)",         *[_pct(agg_by_mode[m].em_rate) for m in ordered_modes]],
        ["Component F1 (Micro)",         *[f"{agg_by_mode[m].micro_f1:.4f}" for m in ordered_modes]],
        ["Component Precision (Micro)",  *[f"{agg_by_mode[m].micro_precision:.4f}" for m in ordered_modes]],
        ["Component Recall (Micro)",     *[f"{agg_by_mode[m].micro_recall:.4f}" for m in ordered_modes]],
        ["Executability (PG Success)",   *[exec_ok_by_mode[m] for m in ordered_modes]],
        ["Schema Validity (AST)",        *[_pct(agg_by_mode[m].schema_rate) for m in ordered_modes]],
        ["Avg Inference Time (s)",       *[_fmt(agg_by_mode[m].avg_runtime, 2) for m in ordered_modes]],
    ]
    clause_rows = []
    for pfx, lbl in [("TABLE", "TABLE"), ("SEL", "SELECT"), ("JOINON", "JOIN / ON"),
                     ("WHERE", "WHERE"), ("GROUP", "GROUP BY"), ("ORDER", "ORDER BY"), ("LIMIT", "LIMIT")]:
        row_c = [f"{lbl} F1 (Macro)"]
        for m in ordered_modes:
            f1_v, p_cnt, ex_cnt = agg_by_mode[m].macro_prefix_f1(pfx)
            row_c.append(f"{f1_v:.4f} ({ex_cnt}/{p_cnt})" if p_cnt > 0 else "N/A")
        clause_rows.append(row_c)

    hdr_ab = ["Metrik"] + [disp_names.get(m, m) for m in ordered_modes]
    with ablation_path.open("w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("  TABEL PERBANDINGAN ABLASI (4 KONFIGURASI, N = 100)\n")
        f.write("=" * 80 + "\n\n")
        f.write("1. METRIK UTAMA & PELENGKAP (Sumber Tabel 2)\n\n")
        f.write(_ascii_box_table(hdr_ab, main_rows) + "\n\n")
        f.write("2. COMPONENT MATCHING F1 PER KLAUSA — MACRO AVG (Sumber Gambar 5)\n")
        f.write("   Format: Macro-F1 (jumlah kueri cocok penuh / jumlah kueri memuat klausa)\n\n")
        f.write(_ascii_box_table(hdr_ab, clause_rows) + "\n")
    print(f"[OUT] Ablation Table      -> 01_summary/{ablation_path.name}")

    # --- Per-mode Output Files ---
    for mode in modes_present:
        mode_dir = by_mode_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        mode_results = results_by_mode.get(mode, [])
        
        # 1. Text report
        mode_out_path = mode_dir / "report.txt"
        with mode_out_path.open("w", encoding="utf-8") as f:
            write_report(
                f,
                results_by_mode=results_by_mode,
                modes_present=[mode],
                ex_available=use_ex,
                report_timestamp=timestamp,
            )

        # 2. Per-Test Detail Report (file terpisah)
        mode_pertest_path = mode_dir / "per_test.txt"
        write_per_test_report(
            mode_pertest_path,
            results=mode_results,
            mode=mode,
            report_timestamp=timestamp,
        )

        # 3. Detail CSV
        mode_csv_path = mode_dir / "detail.csv"
        write_detail_csv(mode_csv_path, mode_results)

        # 4. Summary CSV
        mode_sumcsv_path = mode_dir / "summary.csv"
        write_summary_csv(mode_sumcsv_path, results_by_mode, [mode])

        # 5. JSON Summary
        mode_json_path = mode_dir / "summary.json"
        write_json_summary(mode_json_path, results_by_mode, [mode])

        print(f"[OUT] Output files ({mode}) -> 05_by_mode/{mode}/")
        print(f"      Main report   : report.txt")
        print(f"      Per-Test file : per_test.txt")
        print(f"      Detail CSV    : detail.csv")


    # --- Combined ALL MODES Report ---
    if len(modes_present) > 1:
        combined_txt_path = summary_dir / "report_all_modes.txt"
        with combined_txt_path.open("w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("  Q1 Journal Evaluation Report — ALL MODES\n")
            f.write("=" * 70 + "\n")
            f.write(f"Generated : {timestamp}\n")
            f.write(f"Modes     : {', '.join(modes_present)}\n\n\n")
            write_report(
                f,
                results_by_mode=results_by_mode,
                modes_present=modes_present,
                ex_available=use_ex,
                report_timestamp=timestamp,
                skip_header=True,
            )
        print(f"[OUT] Combined ALL MODES  -> 01_summary/{combined_txt_path.name}")

        # Combined Detail CSV
        combined_csv_path = detail_dir / "detail_all_modes.csv"
        all_results_combined: List[TestResult] = []
        for m in modes_present:
            all_results_combined.extend(results_by_mode.get(m, []))
        write_detail_csv(combined_csv_path, all_results_combined)

        # Combined Summary CSV & JSON
        combined_sumcsv_path = summary_dir / "summary_all_modes.csv"
        write_summary_csv(combined_sumcsv_path, results_by_mode, modes_present)
        combined_json_path = summary_dir / "summary_all_modes.json"
        write_json_summary(combined_json_path, results_by_mode, modes_present)
        print(f"[OUT] Combined CSVs/JSON  -> 02_detail_per_query/{combined_csv_path.name}, 01_summary/{combined_json_path.name}")

    # Deep Error Analysis (optional)
    if args.deep_errors:
        print(f"\n[DEEP] Generating deep error analysis...")
        write_deep_error_analysis(
            results_by_mode=results_by_mode,
            modes=modes_present,
            out_dir=out_dir,
            only_failures=args.failures_only,
            breakdown_dir=Path(args.breakdown_dir),
        )

    # ── Statistical Analysis (McNemar untuk EX dan statistik deskriptif latensi) ──
    try:
        write_statistical_analysis(results_by_mode, out_dir, timestamp)
    except Exception as e:
        print(f"[WARN] Failed to write statistical analysis: {e}")

    # ── Print quick summary ───────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  QUICK SUMMARY")
    print(f"{'='*60}")
    header = f"{'Mode':<18} {'EM':>8} {'F1':>8} {'EX':>8} {'Parse':>8} {'AvgTime':>10}"
    print(header)
    print("-" * 64)
    for mode in modes_present:
        agg = AggStats()
        for r in results_by_mode.get(mode, []):
            agg.add(r)
        ex_str  = _pct(agg.ex_rate) if use_ex else "N/A"
        rt_str  = f"{agg.avg_runtime:.1f}s" if agg.avg_runtime else "N/A"
        print(f"  {mode:<16} {_pct(agg.em_rate):>8} {agg.micro_f1:>8.4f} {ex_str:>8} {_pct(agg.schema_rate):>8} {rt_str:>10}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
