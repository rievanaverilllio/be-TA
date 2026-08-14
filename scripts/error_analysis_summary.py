import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Force UTF-8 output on Windows to avoid UnicodeEncodeError with special chars
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EVAL_DIR = PROJECT_ROOT / "evaluasi-growntruth"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
EVAL_REPORT_CANDIDATES = [
    EVAL_DIR / "evaluasi_growntruth_type.txt",
    PROJECT_ROOT / "test-growntruth" / "output" / "test_growntruth_type.txt",
]

# pyrefly: ignore [missing-import]
import evaluasi_growntruth_type as eg


def _parse_block(block: str) -> dict:
    q = re.search(r"^question:\s*(.*)$", block, flags=re.MULTILINE)
    g = re.search(r"^gold_answer:\s*(.*)$", block, flags=re.MULTILINE)
    p = re.search(r"^pred_answer:\s*(.*)$", block, flags=re.MULTILINE)
    f1m = re.search(r"F1=([0-9.]+)", block)
    return {
        "question": (q.group(1).strip() if q else ""),
        "gold_sql": (g.group(1).strip() if g else ""),
        "pred_sql": (p.group(1).strip() if p else ""),
        "f1": (float(f1m.group(1)) if f1m else None),
    }


def _resolve_eval_path() -> Path:
    for candidate in EVAL_REPORT_CANDIDATES:
        if candidate.exists():
            return candidate
    return EVAL_REPORT_CANDIDATES[0]


def _counter_output(counter: Counter[str], limit: int | None = None):
    if not counter:
        return 0
    if limit is None:
        return counter.most_common()
    return counter.most_common(limit)


COMPONENT_ORDER = [
    "SELECT",
    "FROM / TABLE",
    "JOIN",
    "WHERE",
    "GROUP BY",
    "HAVING",
    "ORDER BY",
    "LIMIT",
    "AGGREGATION",
    "NESTED QUERY / SUBQUERY",
]


def _component_output(counter: Counter[str]):
    return [[label, counter.get(label, 0)] for label in COMPONENT_ORDER]


def _level_bucket() -> dict:
    return {
        "missing_by_kind": Counter(),
        "extra_by_kind": Counter(),
        "missing_components": Counter(),
        "extra_components": Counter(),
        "missing_by_component": Counter(),
        "extra_by_component": Counter(),
    }


def _is_nested_query_component(component: str) -> bool:
    component_l = component.lower()
    return "(select" in component_l or "select " in component_l or " in (select" in component_l


def _is_aggregation_component(component: str) -> bool:
    component_l = component.lower()
    return any(func in component_l for func in ("count(", "sum(", "avg(", "min(", "max("))


def _component_category(component: str) -> str:
    prefix, _, body = component.partition(":")
    body_l = body.lower().strip()
    prefix_l = prefix.lower().strip()

    if _is_nested_query_component(component):
        return "NESTED QUERY / SUBQUERY"
    if prefix_l == "table":
        return "FROM / TABLE"
    if prefix_l == "joinon":
        return "JOIN"
    if prefix_l == "where":
        return "WHERE"
    if prefix_l == "group":
        if " having " in f" {body_l} ":
            return "HAVING"
        return "GROUP BY"
    if prefix_l == "order":
        return "ORDER BY"
    if prefix_l == "limit":
        return "LIMIT"
    if prefix_l == "sel":
        if _is_aggregation_component(component):
            return "AGGREGATION"
        return "SELECT"

    if _is_aggregation_component(component):
        return "AGGREGATION"
    return prefix.upper() or "UNKNOWN"


# ===========================================================
# HELPER: locate & parse a single TEST block from eval report
# ===========================================================

def _find_test_block(text: str, target_id: int) -> Optional[Tuple[str, str, str]]:
    """Find the block for target_id in eval report text.

    Returns (level, block_text, full_header_line) or None.
    """
    test_header_re = re.compile(
        r"^TEST\s+(?P<test_id>\d+)(?:\s+\[(?P<level>[^\]]+)\])?.*$",
        flags=re.MULTILINE,
    )
    matches = list(test_header_re.finditer(text))
    for idx, match in enumerate(matches):
        if int(match.group("test_id")) == target_id:
            level = (match.group("level") or "").strip()
            block_start = match.end()
            block_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            return level, text[block_start:block_end], match.group(0)
    return None


def _parse_block_full(block: str) -> Dict[str, Any]:
    """Parse all fields from a TEST block in the eval report."""
    q   = re.search(r"^question:\s*(.*)$", block, flags=re.MULTILINE)
    sv  = re.search(r"^schema_valid:\s*(\d+)", block, flags=re.MULTILINE)
    svl = re.search(r"^schema_violations:\s*(.+)$", block, flags=re.MULTILINE)
    g   = re.search(r"^gold_answer:\s*(.*)$", block, flags=re.MULTILINE)
    p   = re.search(r"^pred_answer:\s*(.*)$", block, flags=re.MULTILINE)
    sc  = re.search(r"^score:\s*(.*)$", block, flags=re.MULTILINE)
    ee  = re.search(r"^execution_error:\s*(.*)$", block, flags=re.MULTILINE)
    f1m = re.search(r"F1=([0-9.]+)", block)
    exm = re.search(r"EX=(\d+)", block)
    pm  = re.search(r"P=([0-9.]+)", block)
    rm  = re.search(r"R=([0-9.]+)", block)
    tpm = re.search(r"\(TP=(\d+),\s*FP=(\d+),\s*FN=(\d+)\)", block)
    return {
        "question":         (q.group(1).strip()   if q   else ""),
        "schema_valid":     (sv.group(1).strip()  if sv  else "?"),
        "schema_violations":(svl.group(1).strip() if svl else ""),
        "gold_sql":         (g.group(1).strip()   if g   else ""),
        "pred_sql":         (p.group(1).strip()   if p   else ""),
        "score_line":       (sc.group(1).strip()  if sc  else ""),
        "execution_error":  (ee.group(1).strip()  if ee  else ""),
        "f1":               (float(f1m.group(1))  if f1m else None),
        "ex":               (int(exm.group(1))    if exm else None),
        "precision":        (float(pm.group(1))   if pm  else None),
        "recall":           (float(rm.group(1))   if rm  else None),
        "tp":               (int(tpm.group(1))     if tpm else None),
        "fp":               (int(tpm.group(2))     if tpm else None),
        "fn":               (int(tpm.group(3))     if tpm else None),
    }


def _read_breakdown_file(test_id: int) -> Optional[str]:
    """Try to read breakdown_test<N>.txt from the breakdown directory."""
    bd_path = (
        PROJECT_ROOT
        / "test-growntruth"
        / "breakdown"
        / f"breakdown_test{test_id:02d}.txt"
    )
    if bd_path.exists():
        return bd_path.read_text(encoding="utf-8")
    return None


def _parse_breakdown_splade(bd_text: str) -> Dict[str, Any]:
    """Extract SPLADE and Query Decomp sections from a breakdown file."""
    result: Dict[str, Any] = {}
    # Allowed Tables
    m = re.search(r"Allowed Tables \((\d+)\):(.+?)(?=\n\n|\Z)", bd_text, re.DOTALL)
    if m:
        result["allowed_tables"] = [
            ln.strip().lstrip("- ") for ln in m.group(2).splitlines() if ln.strip().startswith("-")
        ]

    # SPLADE Candidates Raw
    m = re.search(r"SPLADE Candidates Raw \((\d+)\)[^:]*:(.+?)(?=\n\n|\Z)", bd_text, re.DOTALL)
    if m:
        result["splade_count"] = int(m.group(1))
        result["splade_candidates"] = [
            re.sub(r"^\s*\d+\.\s*", "", ln).strip()
            for ln in m.group(2).splitlines() if re.search(r"^\s*\d+\.", ln)
        ]

    # Final Columns After Reasoning
    m = re.search(r"Final Columns After Reasoning \((\d+)\):(.+?)(?=\n\n|\Z)", bd_text, re.DOTALL)
    if m:
        result["final_columns"] = [
            re.sub(r"^\s*\d+\.\s*", "", ln).strip()
            for ln in m.group(2).splitlines() if re.search(r"^\s*\d+\.", ln)
        ]

    # Intent
    m = re.search(r"intent\s+:\s*(.+)", bd_text)
    if m:
        result["intent"] = m.group(1).strip()

    # Required tables
    m = re.search(r"required_tables\s+:\s*(.+)", bd_text)
    if m:
        result["required_tables"] = m.group(1).strip()

    # Join needed
    m = re.search(r"join_needed\s+:\s*(\S+)", bd_text)
    if m:
        result["join_needed"] = m.group(1).strip()

    # Nested needed
    m = re.search(r"nested_needed\s+:\s*(\S+)", bd_text)
    if m:
        result["nested_needed"] = m.group(1).strip()

    # nested_pattern
    m = re.search(r"nested_pattern\s+:\s*(\S+)", bd_text)
    if m:
        result["nested_pattern"] = m.group(1).strip()

    # advanced_aggregation_needed
    m = re.search(r"advanced_aggregation_needed\s*:\s*(\S+)", bd_text)
    if m:
        result["advanced_aggregation_needed"] = m.group(1).strip()

    # reasoning_steps
    m = re.search(r"reasoning_steps:(.*?)(?=\n\n|Reasoning Trace RAW|\Z)", bd_text, re.DOTALL)
    if m:
        steps_raw = m.group(1).strip()
        result["reasoning_steps"] = steps_raw

    return result


def _format_test_deep_analysis(
    test_id: int,
    level: str,
    row: Dict[str, Any],
    missing: Set[str],
    extra: Set[str],
    matching: Set[str],
    bd: Optional[Dict[str, Any]],
    mode_label: str = "",
) -> List[str]:
    """Render a detailed per-test error analysis report as lines."""
    SEP = "=" * 72
    sep = "-" * 72
    lines: List[str] = []

    ex_str    = f"EX={row['ex']}" if row["ex"] is not None else "EX=?"
    f1_str    = f"F1={row['f1']:.4f}" if row["f1"] is not None else "F1=?"
    p_str     = f"P={row['precision']:.4f}" if row["precision"] is not None else ""
    r_str     = f"R={row['recall']:.4f}"    if row["recall"]    is not None else ""
    tp_str    = f"TP={row['tp']}, FP={row['fp']}, FN={row['fn']}" if row["tp"] is not None else ""
    status    = "[OK] CORRECT" if row["ex"] == 1 else ("[!!] WRONG" if row["ex"] == 0 else "[?] UNKNOWN")

    lines.append(SEP)
    lines.append(f"DEEP ERROR ANALYSIS - TEST {test_id:02d} [{level}]")
    if mode_label:
        lines.append(f"Mode: {mode_label}")
    lines.append(SEP)
    lines.append("")

    # ── Overview ──
    lines.append("[OVERVIEW]")
    lines.append(f"  Status       : {status}")
    lines.append(f"  Scores       : {ex_str} | {f1_str} | {p_str} | {r_str}")
    if tp_str:
        lines.append(f"  Components   : {tp_str}")
    lines.append(f"  Schema Valid : {row['schema_valid']}")
    if row["schema_violations"]:
        lines.append(f"  Schema Errors: {row['schema_violations']}")
    if row["execution_error"]:
        lines.append(f"  Exec Error   : {row['execution_error']}")
    lines.append("")

    # ── Query ──
    lines.append(sep)
    lines.append("[QUERY]")
    lines.append(f"  {row['question']}")
    lines.append("")

    # ── SQL Comparison ──
    lines.append(sep)
    lines.append("[SQL COMPARISON]")
    lines.append("  GOLD:")
    lines.append(f"    {row['gold_sql']}")
    lines.append("")
    lines.append("  PRED:")
    lines.append(f"    {row['pred_sql']}")
    lines.append("")

    # ── Component Matching ──
    lines.append(sep)
    lines.append("[COMPONENT MATCHING]")
    lines.append("")

    if matching:
        lines.append(f"  [OK] MATCHED ({len(matching)}):")
        for c in sorted(matching):
            category = _component_category(c)
            lines.append(f"      [{category:22s}] {c}")
        lines.append("")

    if missing:
        lines.append(f"  [!!] MISSING from PRED -- in GOLD but absent in PRED ({len(missing)}):")
        _missing_by_cat: Dict[str, List[str]] = {}
        for c in missing:
            cat = _component_category(c)
            _missing_by_cat.setdefault(cat, []).append(c)
        for cat in COMPONENT_ORDER:
            items = _missing_by_cat.get(cat, [])
            if items:
                lines.append(f"      [{cat}]")
                for item in sorted(items):
                    lines.append(f"        - {item}")
        lines.append("")

    if extra:
        lines.append(f"  [++] EXTRA in PRED -- not in GOLD ({len(extra)}):")
        _extra_by_cat: Dict[str, List[str]] = {}
        for c in extra:
            cat = _component_category(c)
            _extra_by_cat.setdefault(cat, []).append(c)
        for cat in COMPONENT_ORDER:
            items = _extra_by_cat.get(cat, [])
            if items:
                lines.append(f"      [{cat}]")
                for item in sorted(items):
                    lines.append(f"        + {item}")
        lines.append("")

    if not missing and not extra:
        lines.append("  (Semua komponen SQL cocok)")
        lines.append("")

    # ── Error Root Cause ──
    lines.append(sep)
    lines.append("[ERROR ROOT CAUSE ANALYSIS]")
    lines.append("")
    causes: List[str] = []
    miss_cats = {_component_category(c) for c in missing}
    extra_cats = {_component_category(c) for c in extra}

    if row["schema_violations"]:
        causes.append("[SCHEMA HALLUCINATION] Pred SQL menggunakan kolom/tabel yang tidak ada di skema.")
        causes.append(f"  Pelanggaran: {row['schema_violations']}")
    if row["execution_error"]:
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
    if not causes and row["ex"] == 0:
        causes.append("[SEMANTIC MISMATCH] Struktur komponen mirip tapi hasil eksekusi berbeda (kemungkinan nilai literal atau urutan row).")
    if not causes and row["ex"] == 1:
        causes.append("[CORRECT] Pred SQL menghasilkan hasil yang benar secara eksekusi.")

    for c in causes:
        lines.append(f"  [*] {c}")
    lines.append("")

    # ── SPLADE & Breakdown Integration ──
    if bd:
        lines.append(sep)
        lines.append("[SCHEMA RETRIEVAL - SPLADE (dari breakdown file)]")
        lines.append("")
        allowed = bd.get("allowed_tables", [])
        lines.append(f"  Allowed Tables ({len(allowed)}): {', '.join(allowed)}")
        splade = bd.get("splade_candidates", [])
        lines.append(f"  SPLADE Candidates Raw ({len(splade)}):")
        for i, c in enumerate(splade, 1):
            lines.append(f"    {i:3d}. {c}")
        final_cols = bd.get("final_columns", [])
        lines.append(f"  Final Columns After Reasoning ({len(final_cols)}): {', '.join(final_cols)}")
        lines.append("")

        lines.append(sep)
        lines.append("[QUERY DECOMPOSITION - CoT REASONING TRACE (dari breakdown file)]")
        lines.append("")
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

        # Diagnosis: mismatch antara CoT reasoning dan gold SQL
        lines.append(sep)
        lines.append("[REASONING vs GOLD SQL DIAGNOSIS]")
        lines.append("")
        diags: List[str] = []
        gold_has_join = " join " in row["gold_sql"].lower()
        cot_join = (bd.get("join_needed", "").lower() == "true")
        if gold_has_join and not cot_join:
            diags.append(
                f"[!] Gold SQL memerlukan JOIN, tapi CoT memprediksi join_needed=False."
            )
        if not gold_has_join and cot_join:
            diags.append("[!] CoT memprediksi join_needed=True, tapi Gold SQL tidak menggunakan JOIN.")

        gold_has_subquery = "(select" in row["gold_sql"].lower()
        cot_nested = (bd.get("nested_needed", "").lower() == "true")
        if gold_has_subquery and not cot_nested:
            diags.append("[!] Gold SQL menggunakan subquery, tapi CoT memprediksi nested_needed=False.")
        if not gold_has_subquery and cot_nested:
            diags.append("[!] CoT memprediksi nested_needed=True, tapi Gold SQL tidak menggunakan subquery.")

        # Cek apakah kolom-kolom kunci dari gold ada di SPLADE candidates
        gold_sql_lower = row["gold_sql"].lower()
        splade_lc = [s.lower() for s in splade]
        gold_cols_in_splade = [c for c in splade_lc if c.split(".")[-1] in gold_sql_lower]
        missing_from_splade = []
        for tbl_col in splade_lc:
            col = tbl_col.split(".")[-1]
            # trivially skip very generic names
            if len(col) < 3:
                continue
        # Reverse: find gold table.col patterns not in SPLADE
        gold_col_pats = re.findall(r"\b([a-z_]+)\.([a-z_]+)\b", row["gold_sql"].lower())
        for tbl, col in gold_col_pats:
            if f"{tbl}.{col}" not in splade_lc and tbl not in ("ed", "ee", "td", "rd"):
                missing_from_splade.append(f"{tbl}.{col}")
        if missing_from_splade:
            diags.append(
                f"[!] Kolom gold tidak ditemukan di SPLADE candidates: {', '.join(set(missing_from_splade))}"
            )

        if not diags:
            diags.append("[OK] Tidak ada perbedaan signifikan antara CoT reasoning dan Gold SQL (structural).")
        for d in diags:
            lines.append(f"  {d}")
        lines.append("")

    lines.append(SEP)
    return lines


# ===========================================================
# MULTI-MODE: aggregate analysis helper (unchanged logic)
# ===========================================================

def _run_aggregate_analysis(eval_path: Path) -> None:
    """Run the original aggregate error analysis and write JSON."""
    if not eval_path.exists():
        raise SystemExit(f"Missing file: {eval_path}")

    text = eval_path.read_text(encoding="utf-8")

    test_header_re = re.compile(
        r"^TEST\s+(?P<test_id>\d+)(?:\s+\[(?P<level>[^\]]+)\])?.*$",
        flags=re.MULTILINE,
    )
    test_matches = list(test_header_re.finditer(text))

    missing_by_kind: Counter[str] = Counter()
    extra_by_kind: Counter[str] = Counter()
    missing_by_level: Counter[str] = Counter()
    extra_by_level: Counter[str] = Counter()
    missing_components: Counter[str] = Counter()
    extra_components: Counter[str] = Counter()
    missing_by_component: Counter[str] = Counter()
    extra_by_component: Counter[str] = Counter()
    level_breakdown: dict[str, dict] = {}

    worst: list[tuple[float, int, str, int, int, str, str, str]] = []

    for index, match in enumerate(test_matches):
        test_id = int(match.group("test_id"))
        level = (match.group("level") or "").strip()
        block_start = match.end()
        block_end = test_matches[index + 1].start() if index + 1 < len(test_matches) else len(text)
        block = text[block_start:block_end]
        row = _parse_block(block)

        ignore_order_by = False
        gold = eg.extract_components(row["gold_sql"], ignore_order_by=ignore_order_by)
        pred = eg.extract_components(row["pred_sql"], ignore_order_by=ignore_order_by)

        missing = gold - pred
        extra = pred - gold

        if level and level not in level_breakdown:
            level_breakdown[level] = _level_bucket()

        level_bucket = level_breakdown.get(level)

        for c in missing:
            kind = c.split(":", 1)[0]
            component_category = _component_category(c)
            missing_by_kind[kind] += 1
            missing_components[c] += 1
            missing_by_component[component_category] += 1
            if level_bucket is not None:
                level_bucket["missing_by_kind"][kind] += 1
                level_bucket["missing_components"][c] += 1
                level_bucket["missing_by_component"][component_category] += 1
        if level:
            missing_by_level[level] += len(missing)
        for c in extra:
            kind = c.split(":", 1)[0]
            component_category = _component_category(c)
            extra_by_kind[kind] += 1
            extra_components[c] += 1
            extra_by_component[component_category] += 1
            if level_bucket is not None:
                level_bucket["extra_by_kind"][kind] += 1
                level_bucket["extra_components"][c] += 1
                level_bucket["extra_by_component"][component_category] += 1
        if level:
            extra_by_level[level] += len(extra)

        if row["f1"] is not None:
            worst.append(
                (
                    float(row["f1"]),
                    test_id,
                    level,
                    len(missing),
                    len(extra),
                    row["question"],
                    row["gold_sql"],
                    row["pred_sql"],
                )
            )

    worst.sort(key=lambda x: x[0])

    out = {
        "missing_by_kind": _counter_output(missing_by_kind),
        "extra_by_kind": _counter_output(extra_by_kind),
        "missing_by_level": _counter_output(missing_by_level),
        "extra_by_level": _counter_output(extra_by_level),
        "missing_by_component": _component_output(missing_by_component),
        "extra_by_component": _component_output(extra_by_component),
        "top_missing_components": _counter_output(missing_components, 50),
        "top_extra_components": _counter_output(extra_components, 50),
        "level_breakdown": {
            level: {
                "missing_by_kind": _counter_output(bucket["missing_by_kind"]),
                "extra_by_kind": _counter_output(bucket["extra_by_kind"]),
                "missing_by_component": _component_output(bucket["missing_by_component"]),
                "extra_by_component": _component_output(bucket["extra_by_component"]),
                "top_missing_components": _counter_output(bucket["missing_components"], 50),
                "top_extra_components": _counter_output(bucket["extra_components"], 50),
            }
            for level, bucket in level_breakdown.items()
        },
        "worst_20": [
            {
                "test_id": tid,
                "level": level,
                "f1": f1,
                "missing_n": missn,
                "extra_n": extran,
                "question": q,
                "gold_sql": gs,
                "pred_sql": ps,
            }
            for (f1, tid, level, missn, extran, q, gs, ps) in worst[:20]
        ],
    }

    output_path = PROJECT_ROOT / "error_analysis_summary.json"
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Error analysis for Text2SQL evaluation results."
    )
    parser.add_argument(
        "--test",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Tampilkan analisis error mendalam untuk TEST N saja. "
            "Jika tidak diisi, jalankan analisis agregat dan tulis error_analysis_summary.json."
        ),
    )
    parser.add_argument(
        "--eval",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Path ke file eval report (misal evaluasi_growntruth_type_only_cot.txt). "
            "Jika tidak diisi, pakai file default."
        ),
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        metavar="PATH",
        help="Simpan output --test N ke file ini (selain dicetak ke terminal).",
    )
    args = parser.parse_args()

    # Resolve eval report path
    if args.eval:
        eval_path = Path(args.eval)
    else:
        eval_path = _resolve_eval_path()

    if not eval_path.exists():
        raise SystemExit(f"Missing eval report: {eval_path}")

    # ── Mode: deep single-test analysis ──
    if args.test is not None:
        target_id = int(args.test)
        text = eval_path.read_text(encoding="utf-8")
        found = _find_test_block(text, target_id)
        if found is None:
            raise SystemExit(f"TEST {target_id:02d} tidak ditemukan di {eval_path}")

        level, block, header = found
        row = _parse_block_full(block)

        ignore_order_by = False
        gold_comps = eg.extract_components(row["gold_sql"], ignore_order_by=ignore_order_by)
        pred_comps = eg.extract_components(row["pred_sql"], ignore_order_by=ignore_order_by)
        missing = gold_comps - pred_comps
        extra   = pred_comps - gold_comps
        matching = gold_comps & pred_comps

        # Try to load breakdown file for SPLADE + CoT info
        bd_text = _read_breakdown_file(target_id)
        bd = _parse_breakdown_splade(bd_text) if bd_text else None

        # Infer mode label from eval path filename
        mode_label = ""
        stem = eval_path.stem
        for suffix in ("_cot_splade", "_only_cot", "_only_splade", "_baseline"):
            if stem.endswith(suffix):
                mode_label = suffix.lstrip("_").upper()
                break

        output_lines = _format_test_deep_analysis(
            test_id=target_id,
            level=level,
            row=row,
            missing=missing,
            extra=extra,
            matching=matching,
            bd=bd,
            mode_label=mode_label,
        )

        report_text = "\n".join(output_lines)
        print(report_text)

        out_path = Path(args.out) if args.out else PROJECT_ROOT / f"error_analysis_test_{target_id:02d}.txt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report_text + "\n", encoding="utf-8")
        print(f"\nAnalisis ditulis ke: {out_path}")

        if bd_text is None:
            print(
                f"\n[Info] Tidak ada breakdown file untuk TEST {target_id:02d}. "
                f"Jalankan: python test-growntruth/test_growntruth_type.py --show-test {target_id} "
                f"untuk menghasilkan breakdown SPLADE + CoT."
            )
        return

    # ── Mode: aggregate analysis (default) ──
    _run_aggregate_analysis(eval_path)


if __name__ == "__main__":
    main()
