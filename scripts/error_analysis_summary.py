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


def main() -> None:
    eval_path = EVAL_DIR / "evaluasi_growntruth_type.txt"
    if not eval_path.exists():
        raise SystemExit(f"Missing file: {eval_path}")

    text = eval_path.read_text(encoding="utf-8")

    # re.split gives: preamble, id1, block1, id2, block2, ...
    # Match lines like: 'TEST 01 [Medium]' or 'TEST 1'
    parts = re.split(r"^TEST\s+(\d+)\b.*$", text, flags=re.MULTILINE)

    missing_by_kind: Counter[str] = Counter()
    extra_by_kind: Counter[str] = Counter()
    missing_components: Counter[str] = Counter()
    extra_components: Counter[str] = Counter()

    worst: list[tuple[float, int, int, int, str, str, str]] = []

    for i in range(1, len(parts), 2):
        test_id = int(parts[i])
        block = parts[i + 1]
        row = _parse_block(block)

        ignore_order_by = not eg._question_requires_order_by(row["question"])
        gold = eg.extract_components(row["gold_sql"], ignore_order_by=ignore_order_by)
        pred = eg.extract_components(row["pred_sql"], ignore_order_by=ignore_order_by)

        missing = gold - pred
        extra = pred - gold

        for c in missing:
            missing_by_kind[c.split(":", 1)[0]] += 1
            missing_components[c] += 1
        for c in extra:
            extra_by_kind[c.split(":", 1)[0]] += 1
            extra_components[c] += 1

        if row["f1"] is not None:
            worst.append(
                (
                    float(row["f1"]),
                    test_id,
                    len(missing),
                    len(extra),
                    row["question"],
                    row["gold_sql"],
                    row["pred_sql"],
                )
            )

    worst.sort(key=lambda x: x[0])

    out = {
        "missing_by_kind": missing_by_kind.most_common(),
        "extra_by_kind": extra_by_kind.most_common(),
        "top_missing_components": missing_components.most_common(50),
        "top_extra_components": extra_components.most_common(50),
        "worst_20": [
            {
                "test_id": tid,
                "f1": f1,
                "missing_n": missn,
                "extra_n": extran,
                "question": q,
                "gold_sql": gs,
                "pred_sql": ps,
            }
            for (f1, tid, missn, extran, q, gs, ps) in worst[:20]
        ],
    }

    output_path = PROJECT_ROOT / "error_analysis_summary.json"
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output_path}")




if __name__ == "__main__":
    main()
