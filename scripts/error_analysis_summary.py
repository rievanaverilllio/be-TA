import json
import re
import sys
from collections import Counter
from pathlib import Path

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


def main() -> None:
    eval_path = _resolve_eval_path()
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

    worst: list[tuple[float, int, str, int, int, str, str, str]] = []

    for index, match in enumerate(test_matches):
        test_id = int(match.group("test_id"))
        level = (match.group("level") or "").strip()
        block_start = match.end()
        block_end = test_matches[index + 1].start() if index + 1 < len(test_matches) else len(text)
        block = text[block_start:block_end]
        row = _parse_block(block)

        ignore_order_by = not eg._question_requires_order_by(row["question"])
        gold = eg.extract_components(row["gold_sql"], ignore_order_by=ignore_order_by)
        pred = eg.extract_components(row["pred_sql"], ignore_order_by=ignore_order_by)

        missing = gold - pred
        extra = pred - gold

        for c in missing:
            missing_by_kind[c.split(":", 1)[0]] += 1
            missing_components[c] += 1
        if level:
            missing_by_level[level] += len(missing)
        for c in extra:
            extra_by_kind[c.split(":", 1)[0]] += 1
            extra_components[c] += 1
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
        "top_missing_components": _counter_output(missing_components, 50),
        "top_extra_components": _counter_output(extra_components, 50),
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




if __name__ == "__main__":
    main()
