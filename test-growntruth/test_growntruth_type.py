import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GROUNDTRUTH = PROJECT_ROOT / "test-growntruth" / "growntruth" / "growntruth_type.txt"
DEFAULT_OUTPUT = PROJECT_ROOT / "test-growntruth" / "output" / "test_growntruth_type.txt"
INFERENCE_SCRIPT = PROJECT_ROOT / "resoning_and_inference" / "01-query_under_standing - cot resoning.py"



@dataclass(frozen=True)
class GroundTruthItem:
    test_id: int
    question: str
    gold_sql: str
    difficulty_type: str = "Unknown"


def _is_valid_sql_start(line: str) -> bool:
    """Return True if the line looks like a real SELECT clause, not prose."""
    stripped = line.strip()
    lowered = stripped.lower()
    if not lowered.startswith("select"):
        return False
    after_select = stripped[6:].lstrip()
    if not after_select:
        return False  # bare "SELECT" with nothing after
    prose_starts = ("-", "#", "*", "Note", "note", "Step", "step",
                    "The", "the", "We", "we", "This", "this",
                    "To", "to", "In", "//", "/*")
    if after_select.startswith(prose_starts):
        return False
    return True


def _clean_sql(sql_text: str) -> str:
    sql_text = (sql_text or "").strip().strip("`")
    lines = [line.rstrip() for line in sql_text.splitlines() if line.strip()]

    statement: List[str] = []
    in_statement = False
    for line in lines:
        lowered = line.strip().lower()
        if not in_statement:
            if lowered.startswith("select") and _is_valid_sql_start(line.strip()):
                in_statement = True
            else:
                continue  # skip prose before SQL
        if in_statement:
            if lowered.startswith("select") and statement and _is_valid_sql_start(line.strip()):
                break
            if line.strip().startswith("```"):
                break
            if statement and line.strip().startswith(("#", "Note:", "note:", "--", "/*", "Step", "step")):
                break
            statement.append(line.strip())
            if line.strip().endswith(";"):
                break

    cleaned = " ".join(statement).strip() if statement else sql_text
    if not cleaned:
        return ""

    # Keep only the first statement (best-effort)
    if ";" in cleaned:
        cleaned = cleaned.split(";", 1)[0].strip() + ";"
    elif not cleaned.endswith(";"):
        cleaned += ";"

    # Detect degenerate case: result is just "SELECT;" (no columns) → fallback
    _bare = cleaned.lower().rstrip()
    if _bare in ("select;", "select") or (_bare.startswith("select") and len(_bare) < 10):
        for line in lines:
            ls = line.strip()
            if ls.lower().startswith("select") and _is_valid_sql_start(ls):
                cleaned = ls if ls.endswith(";") else ls + ";"
                break

    return cleaned



def parse_growntruth(path: Path) -> List[GroundTruthItem]:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"^(?:===\s*(.*?)\s*===|TEST\s+(\d+)\s*)$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError(f"No TEST blocks found in {path}")

    items: List[GroundTruthItem] = []
    current_type = "Unknown"
    for idx, match in enumerate(matches):
        if match.group(1) is not None:
            current_type = match.group(1).strip()
            continue

        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[start:end].strip()

        test_id = int(match.group(2))

        q_match = re.search(r"^question:\s*(.+)$", block, flags=re.MULTILINE | re.IGNORECASE)
        if not q_match:
            raise ValueError(f"Missing question in TEST {test_id}")
        question = q_match.group(1).strip()

        sql_match = re.search(r"^(?:sql|answer):\s*(.*)$", block, flags=re.MULTILINE | re.IGNORECASE)
        if not sql_match:
            raise ValueError(f"Missing answer/SQL in TEST {test_id}")

        sql_start = sql_match.end()
        sql_first_line = sql_match.group(1)
        sql_rest = block[sql_start:]
        gold_sql_raw = (sql_first_line + "\n" + sql_rest).strip()
        gold_sql = _clean_sql(gold_sql_raw)

        items.append(GroundTruthItem(test_id=test_id, question=question, gold_sql=gold_sql, difficulty_type=current_type))

    return items


def _load_inference_module(script_path: Path):
    import importlib.util
    import sys

    if not script_path.exists():
        raise FileNotFoundError(f"Inference script not found: {script_path}")

    module_name = "query_understanding_infer"
    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to import module from: {script_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_existing_test_ids(out_path: Path) -> set[int]:
    if not out_path.exists():
        return set()

    test_ids: set[int] = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("test_id"), int):
            test_ids.add(int(obj["test_id"]))
    return test_ids


def _read_existing_records(out_path: Path) -> Tuple[Dict[int, Dict[str, Any]], List[str]]:
    """Read existing JSONL records.

    Returns:
        - records_by_id: best-effort mapping test_id -> record dict
        - passthrough_lines: lines that couldn't be parsed / don't have test_id
          (preserved when sorting)
    """
    if not out_path.exists():
        return {}, []

    records_by_id: Dict[int, Dict[str, Any]] = {}
    passthrough_lines: List[str] = []
    for raw_line in out_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            if raw_line:
                passthrough_lines.append(raw_line)
            continue
        try:
            obj = json.loads(line)
        except Exception:
            passthrough_lines.append(raw_line)
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("test_id"), int):
            passthrough_lines.append(raw_line)
            continue

        test_id = int(obj["test_id"])
        # If duplicates exist, keep the last occurrence (most recent run)
        records_by_id[test_id] = obj

    return records_by_id, passthrough_lines


def _rewrite_sorted_jsonl(out_path: Path) -> None:
    records_by_id, passthrough_lines = _read_existing_records(out_path)
    if not records_by_id and not passthrough_lines:
        return

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    sorted_ids = sorted(records_by_id.keys())

    with tmp_path.open("w", encoding="utf-8") as f:
        for test_id in sorted_ids:
            f.write(json.dumps(records_by_id[test_id], ensure_ascii=False) + "\n")
        for raw_line in passthrough_lines:
            # Preserve any non-JSONL/comment lines (placed after sorted records)
            f.write(raw_line.rstrip("\n") + "\n")

    tmp_path.replace(out_path)


def run_inference_import(
    mod,
    question: str,
    *,
    top_k: int,
    top_k_tables: int,
    restrict: bool,
    limit: int,
    max_tokens: int,
    reasoning_max_tokens: int,
    sql_max_tokens: int,
    no_desc: bool,
    splade_no_desc: bool,
    splade_no_table_desc_in_col: bool,
    static_rules: bool,
    no_store: bool,
    ctx: int,
    disable_splade: bool,
    disable_decomp: bool,
    step_printer=None,
    emit_step_trace: bool = False,
) -> Dict[str, Any]:
    # Configure ctx like CLI does
    mod.__dict__["_llm_ctx"] = int(ctx)

    result = mod.ask(
        question,
        top_k=top_k,
        top_k_tables=top_k_tables,
        restrict_to_top_tables=restrict,
        limit=limit,
        max_tokens=max_tokens,
        reasoning_max_tokens=reasoning_max_tokens,
        sql_max_tokens=sql_max_tokens,
        include_desc=not no_desc,
        use_static_rules=static_rules,
        splade_use_desc=not splade_no_desc,
        splade_include_table_desc_in_col=not splade_no_table_desc_in_col,
        use_vector_store=not no_store,
        disable_splade=disable_splade,
        disable_decomp=disable_decomp,
        step_printer=step_printer,
        emit_step_trace=emit_step_trace,
    )
    return result


_STEP_LABEL = {
    "1": "Identifikasi output yang diinginkan",
    "2": "Tentukan strategi query (join/nested/agregasi)",
    "3": "Pilih tabel dan kolom relevan",
    "4": "Susun kondisi filter / subquery",
    "5": "Ringkasan flag reasoning (join/nested/agg)",
}


def _format_reasoning_steps(raw: str, indent: str = "    ", max_width: int = 68) -> List[str]:
    """Split compact 'S1:... S2:... S3:...' into per-step indented lines.

    Each step is put on its own line with a short description label.
    Long step content is word-wrapped at max_width characters.
    """
    import re as _re
    import textwrap as _tw

    raw = (raw or "").strip()
    if not raw:
        return []

    # Split on pattern S<digit>: (keep delimiter)
    parts = _re.split(r"(?=S\d+:)", raw)
    parts = [p.strip().rstrip(".") for p in parts if p.strip()]

    result_lines: List[str] = []
    for part in parts:
        m = _re.match(r"^S(\d+):(.*)$", part, _re.DOTALL)
        if not m:
            # Tidak cocok pola — tampilkan apa adanya dengan wrap
            wrapped = _tw.wrap(part, width=max_width, subsequent_indent=indent + "  ")
            result_lines.extend(wrapped or [part])
            continue

        step_num = m.group(1)
        content = m.group(2).strip()
        label = _STEP_LABEL.get(step_num, f"Step {step_num}")
        header = f"{indent}[S{step_num}] {label}"
        result_lines.append(header)

        # Word-wrap isi step
        body_indent = indent + "       "
        wrapped = _tw.wrap(content, width=max_width, initial_indent=body_indent,
                           subsequent_indent=body_indent)
        if wrapped:
            result_lines.extend(wrapped)
        elif content:
            result_lines.append(body_indent + content)

    return result_lines


def _write_breakdown(
    path: Path,
    *,
    test_id: int,
    question: str,
    gold_sql: str,
    difficulty_type: str,
    result: Dict[str, Any],
    mode: str,
    disable_splade: bool,
    disable_decomp: bool,
    top_k: int,
    top_k_tables: int,
    restrict: bool,
) -> None:
    """Write a rich breakdown file for a single test: SPLADE + Query Decomposition + SQL."""
    import datetime as _dt

    _trace = result.get("reasoning_trace") or {}
    _splade_raw = result.get("splade_candidates_raw", [])
    _allowed_tbls = result.get("allowed_tables", [])
    _final_cols = result.get("columns", [])
    _violations = result.get("schema_violations") or []

    lines: List[str] = []
    lines.append("=" * 70)
    lines.append(f"BREAKDOWN TEST {test_id:02d}")
    lines.append(f"Generated : {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Mode      : {mode}")
    lines.append(f"Difficulty: {difficulty_type}")
    lines.append("=" * 70)
    lines.append("")
    lines.append("[QUERY]")
    lines.append(f"  {question}")
    lines.append("")
    lines.append("[GOLD SQL]")
    lines.append(f"  {gold_sql}")
    lines.append("")

    # ── SPLADE / Schema Retrieval ──
    lines.append("-" * 70)
    lines.append("[SCHEMA RETRIEVAL - SPLADE]")
    lines.append("-" * 70)
    lines.append(f"  disable_splade : {disable_splade}")
    lines.append(f"  top_k          : {top_k}")
    lines.append(f"  top_k_tables   : {top_k_tables}")
    lines.append(f"  restrict       : {restrict}")
    lines.append("")
    lines.append(f"  Allowed Tables ({len(_allowed_tbls)}):")
    for t in _allowed_tbls:
        lines.append(f"    - {t}")
    lines.append("")
    lines.append(f"  SPLADE Candidates Raw ({len(_splade_raw)}) [before key-column augmentation]:")
    for i, c in enumerate(_splade_raw, 1):
        lines.append(f"    {i:3d}. {c}")
    lines.append("")
    lines.append(f"  Final Columns After Reasoning ({len(_final_cols)}):")
    for i, c in enumerate(_final_cols, 1):
        lines.append(f"    {i:3d}. {c}")
    lines.append("")

    # ── Query Decomposition / CoT Reasoning ──
    lines.append("-" * 70)
    lines.append("[QUERY DECOMPOSITION - CoT REASONING TRACE]")
    lines.append("-" * 70)
    lines.append(f"  disable_decomp             : {disable_decomp}")
    lines.append("")
    lines.append(f"  intent                     : {_trace.get('intent', '(none)')}")
    lines.append(f"  required_tables            : {_trace.get('required_tables', [])}")
    lines.append(f"  selected_columns           : {_trace.get('selected_columns', [])}")
    lines.append(f"  join_needed                : {_trace.get('join_needed', False)}")
    lines.append(f"  nested_needed              : {_trace.get('nested_needed', False)}")
    lines.append(f"  nested_pattern             : {_trace.get('nested_pattern', 'none')}")
    lines.append(f"  advanced_aggregation_needed: {_trace.get('advanced_aggregation_needed', False)}")
    lines.append("")
    _rs = _trace.get("reasoning_steps") or ""
    if _rs.strip():
        lines.append("  reasoning_steps:")
        lines.extend(_format_reasoning_steps(_rs, indent="    ", max_width=68))
    lines.append("")
    lines.append("  Reasoning Trace RAW (JSON):")
    lines.append(result.get("reasoning_trace_raw", "").strip())
    lines.append("")

    # ── SQL Generation ──
    lines.append("-" * 70)
    lines.append("[SQL GENERATION]")
    lines.append("-" * 70)
    lines.append(result.get("sql", "").strip())
    lines.append("")
    lines.append(f"  schema_valid     : {result.get('schema_valid', False)}")
    if _violations:
        lines.append("  schema_violations:")
        for v in _violations:
            lines.append(f"    - {v}")
    lines.append("")
    lines.append("=" * 70)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run growntruth questions through the Text2SQL pipeline")
    parser.add_argument("--growntruth", type=str, default=str(DEFAULT_GROUNDTRUTH), help="Path to growntruth.txt")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUTPUT), help="Output file (JSON Lines)")
    parser.add_argument("--resume", action="store_true", help="Skip tests already present in output")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Overwrite output file first (disables auto-resume).",
    )
    parser.add_argument(
        "--join-only",
        action="store_true",
        help="Run only tests whose gold_sql contains JOIN",
    )
    parser.add_argument(
        "--test",
        type=int,
        default=0,
        help="Run only a single test_id (e.g. --test 2). Use 0 to run all tests.",
    )
    parser.add_argument(
        "--script",
        type=str,
        default=str(INFERENCE_SCRIPT),
        help="Path to inference script to run",
    )
    parser.add_argument("--easy", action="store_true", help="Run only Easy level tests")
    parser.add_argument("--medium", action="store_true", help="Run only Medium level tests")
    parser.add_argument("--hard", action="store_true", help="Run only Hard level tests")
    parser.add_argument("--extra", action="store_true", help="Run only Extra (Nested Query) level tests")


    # Pass-through options (match inference CLI)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--top_k_tables", type=int, default=5)
    parser.add_argument("--restrict", action="store_true")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--reasoning_max_tokens", type=int, default=512)
    parser.add_argument("--sql_max_tokens", type=int, default=512)
    parser.add_argument("--no-desc", action="store_true")
    parser.add_argument("--splade-no-desc", action="store_true")
    parser.add_argument("--splade-no-table-desc-in-col", action="store_true")
    parser.add_argument("--static-rules", action="store_true")
    parser.add_argument("--no-store", action="store_true")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--disable-splade", action="store_true", help="Bypass splade dan gunakan seluruh schema")
    parser.add_argument("--disable-decomp", action="store_true", help="Bypass reasoning trace dan gunakan dummy neutral trace")
    parser.add_argument(
        "--disable-both",
        action="store_true",
        help="Kondisi 3: Bypass SPLADE dan Reasoning (baseline — no SPLADE, no decomp)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        help=(
            "Label eksperimen untuk dicatat di output record. "
            "Contoh: --mode cot_splade | --mode only_cot | --mode only_splade | --mode baseline. "
            "Jika tidak diisi, akan diturunkan otomatis dari flag disable-splade/disable-decomp."
        ),
    )
    parser.add_argument(
        "--show-test",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Jalankan TEST N dari groundtruth dan simpan file breakdown lengkap "
            "(SPLADE candidates + Query Decomposition) ke file breakdown/breakdown_test<N>.txt. "
            "Contoh: --show-test 5"
        ),
    )
    parser.add_argument(
        "--breakdown-dir",
        type=str,
        default=None,
        help="Direktori output file breakdown (default: test-growntruth/breakdown/).",
    )

    args = parser.parse_args()

    # --disable-both adalah shortcut untuk --disable-splade + --disable-decomp
    if args.disable_both:
        args.disable_splade = True
        args.disable_decomp = True

    # Turunkan mode label otomatis jika tidak diisi
    if args.mode is None:
        if not args.disable_splade and not args.disable_decomp:
            args.mode = "cot_splade"       # Kondisi 4: Full pipeline (SPLADE + CoT)
        elif args.disable_splade and not args.disable_decomp:
            args.mode = "only_cot"         # Kondisi 1: Hanya CoT, tanpa SPLADE
        elif not args.disable_splade and args.disable_decomp:
            args.mode = "only_splade"      # Kondisi 2: Hanya SPLADE, tanpa CoT
        else:
            args.mode = "baseline"         # Kondisi 3: Tanpa SPLADE dan tanpa CoT

    growntruth_path = Path(args.growntruth)
    out_path = Path(args.out)

    items = parse_growntruth(growntruth_path)

    # Filter items by level if selected
    selected_levels = []
    if args.easy:
        selected_levels.append("Easy")
    if args.medium:
        selected_levels.append("Medium")
    if args.hard:
        selected_levels.append("Hard")
    if args.extra:
        selected_levels.append("Extra (Nested Query)")

    if selected_levels:
        items = [item for item in items if item.difficulty_type in selected_levels]


    if args.test:
        items = [item for item in items if item.test_id == int(args.test)]
        if not items:
            raise SystemExit(f"No TEST {args.test:02d} found in {growntruth_path}")

    if args.join_only:
        items = [item for item in items if re.search(r"\bjoin\b", item.gold_sql, flags=re.IGNORECASE)]

    # If output already exists, default behavior is to auto-resume (never re-run done test_ids).
    # Use --fresh if you want to overwrite and re-run everything.
    if args.fresh:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("", encoding="utf-8")

    done_ids = _read_existing_test_ids(out_path) if out_path.exists() else set()
    expected_ids = sorted({item.test_id for item in items})
    expected_set = set(expected_ids)
    done_relevant = sorted(done_ids & expected_set)
    last_done = max(done_relevant) if done_relevant else 0

    remaining_ids = sorted(expected_set - done_ids)
    missed_before_last = [tid for tid in remaining_ids if tid < last_done]
    after_last = [tid for tid in remaining_ids if tid > last_done]
    to_run_ids = missed_before_last + after_last

    if out_path.exists() and not args.fresh:
        if done_relevant:
            print(f"[RESUME] Found {len(done_relevant)} done tests; last done TEST {last_done:02d}.")
        else:
            print("[RESUME] Output exists but no matching test_ids found for this run.")
        if missed_before_last:
            preview = ", ".join(f"{tid:02d}" for tid in missed_before_last[:30])
            more = " ..." if len(missed_before_last) > 30 else ""
            print(f"[RESUME] Missed tests before last: {preview}{more}")
        if not args.resume:
            print("[INFO] Auto-resume is enabled by default when output exists. Use --fresh to overwrite.")

    # Map test_id -> item for stable scheduling
    items_by_id: Dict[int, GroundTruthItem] = {item.test_id: item for item in items}
    scheduled_items: List[GroundTruthItem] = [items_by_id[tid] for tid in to_run_ids if tid in items_by_id]

    # Ensure project root CWD for relative assets used by inference module
    import os

    os.chdir(PROJECT_ROOT)

    try:
        mod = _load_inference_module(Path(args.script))
    except Exception as exc:
        raise SystemExit(f"Failed to load inference module: {exc}")

    # ── --show-test N: single-test breakdown mode ──
    if getattr(args, "show_test", None) is not None:
        _target_id = int(args.show_test)
        _target_items = [item for item in items if item.test_id == _target_id]
        if not _target_items:
            raise SystemExit(f"[show-test] TEST {_target_id:02d} tidak ditemukan di {growntruth_path}")
        _item = _target_items[0]

        _bd_base = Path(args.breakdown_dir) if getattr(args, "breakdown_dir", None) else PROJECT_ROOT / "test-growntruth" / "breakdown"
        _bd_file = _bd_base / f"breakdown_test{_target_id:02d}.txt"

        print(f"[show-test] Menjalankan TEST {_target_id:02d} ({_item.difficulty_type})")
        print(f"[show-test] Question: {_item.question}")
        print()

        def _show_printer(msg: str) -> None:
            print(msg, flush=True)

        _result = run_inference_import(
            mod,
            _item.question,
            top_k=args.top_k,
            top_k_tables=args.top_k_tables,
            restrict=args.restrict,
            limit=args.limit,
            max_tokens=args.max_tokens,
            reasoning_max_tokens=args.reasoning_max_tokens,
            sql_max_tokens=args.sql_max_tokens,
            no_desc=args.no_desc,
            splade_no_desc=args.splade_no_desc,
            splade_no_table_desc_in_col=args.splade_no_table_desc_in_col,
            static_rules=args.static_rules,
            no_store=args.no_store,
            ctx=args.ctx,
            disable_splade=args.disable_splade,
            disable_decomp=args.disable_decomp,
            step_printer=_show_printer,
            emit_step_trace=True,
        )

        _write_breakdown(
            _bd_file,
            test_id=_target_id,
            question=_item.question,
            gold_sql=_item.gold_sql,
            difficulty_type=_item.difficulty_type,
            result=_result,
            mode=args.mode,
            disable_splade=args.disable_splade,
            disable_decomp=args.disable_decomp,
            top_k=args.top_k,
            top_k_tables=args.top_k_tables,
            restrict=args.restrict,
        )
        print(f"\n[BREAKDOWN] Ditulis ke: {_bd_file}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Print experiment mode banner
    print(f"[EXPERIMENT MODE] {args.mode.upper()} "
          f"(disable_splade={args.disable_splade}, disable_decomp={args.disable_decomp})")
    print(f"[OUTPUT] -> {out_path}")
    print()

    wrote_any = False
    with out_path.open("a", encoding="utf-8") as f:
        for item in scheduled_items:
            if item.test_id in done_ids:
                print(f"[SKIP] TEST {item.test_id:02d} (already in output)")
                continue

            print(f"[RUN] TEST {item.test_id:02d} ({item.difficulty_type}) ...")
            started = time.time()
            record: Dict[str, Any] = {
                "test_id": item.test_id,
                "mode": args.mode,
                "type": item.difficulty_type,
                "question": item.question,
                "gold_sql": item.gold_sql,
            }

            try:
                result = run_inference_import(
                    mod,
                    item.question,
                    top_k=args.top_k,
                    top_k_tables=args.top_k_tables,
                    restrict=args.restrict,
                    limit=args.limit,
                    max_tokens=args.max_tokens,
                    reasoning_max_tokens=args.reasoning_max_tokens,
                    sql_max_tokens=args.sql_max_tokens,
                    no_desc=args.no_desc,
                    splade_no_desc=args.splade_no_desc,
                    splade_no_table_desc_in_col=args.splade_no_table_desc_in_col,
                    static_rules=args.static_rules,
                    no_store=args.no_store,
                    ctx=args.ctx,
                    disable_splade=args.disable_splade,
                    disable_decomp=args.disable_decomp,
                )

                record.update(
                    {
                        "pred_sql": _clean_sql(result.get("sql", "")),
                        "pred_columns": result.get("columns", []),
                        "pred_columns_csv": result.get("columns_csv", ""),
                    }
                )
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                record.update({"pred_sql": "", "error": str(exc)})

            record["runtime_s"] = round(time.time() - started, 3)

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            wrote_any = True

    print(f"Done. Wrote: {out_path}")

    # Ensure output ordering by test_id (useful when missed tests are run first)
    _rewrite_sorted_jsonl(out_path)
    print(f"Sorted output by test_id: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
