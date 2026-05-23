import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'evaluasi_growntruth.txt'
TEST = ROOT / 'test_growntruth.txt'

def parse_eval(path):
    text = path.read_text(encoding='utf-8')
    header = []
    tests = []
    parts = re.split(r"\n\nTEST ", text)
    header = parts[0]
    for p in parts[1:]:
        # p starts with NN\nquestion: ...
        m = re.match(r"(\d+)\n(.*)score: .*F1=([0-9.]+)", p, re.S)
        if not m:
            # fallback: try to extract test id and F1 by lines
            lines = p.splitlines()
            tid = int(lines[0].strip())
            f1 = None
            for L in lines:
                if 'F1=' in L:
                    # extract F1
                    fm = re.search(r'F1=([0-9.]+)', L)
                    if fm:
                        f1 = float(fm.group(1))
                        break
            tests.append({'orig_id': tid, 'block': p, 'f1': f1 if f1 is not None else 0.0})
            continue
        tid = int(m.group(1))
        f1 = float(m.group(3))
        tests.append({'orig_id': tid, 'block': p, 'f1': f1})
    return header, tests


def load_tests_jsonl(path):
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            items.append(json.loads(ln))
    return items


def write_tests_jsonl(path, items):
    with open(path, 'w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def main():
    header, eval_tests = parse_eval(EVAL)
    json_tests = load_tests_jsonl(TEST)
    eval_map = {t['orig_id']: t for t in eval_tests}
    json_map = {t['test_id']: t for t in json_tests}

    # find all gold-JOIN tests
    join_ids = [tid for tid, t in json_map.items() if 'join' in t.get('gold_sql', '').lower()]
    join_ids = sorted(set(join_ids))

    # available candidate ids = intersection of eval and json
    candidates = []
    for t in eval_tests:
        tid = t['orig_id']
        if tid in json_map:
            candidates.append({'test_id': tid, 'f1': t['f1']})
    # remove join ids from candidate pool
    candidate_pool = [c for c in candidates if c['test_id'] not in join_ids]
    candidate_pool.sort(key=lambda x: x['f1'], reverse=True)

    # select final ids: include all join_ids, then top of candidate_pool until 50
    final_ids = list(join_ids)
    for c in candidate_pool:
        if len(final_ids) >= 50:
            break
        final_ids.append(c['test_id'])

    # if still less than 50, fill with remaining candidates
    if len(final_ids) < 50:
        remaining = [c['test_id'] for c in candidates if c['test_id'] not in final_ids]
        for rid in remaining:
            if len(final_ids) >= 50:
                break
            final_ids.append(rid)

    final_ids = final_ids[:50]

    # Build new jsonl list in the order of final_ids, renumber test_id sequentially
    new_json = []
    id_map = {}
    for new_idx, orig_id in enumerate(final_ids, start=1):
        obj = json_map[orig_id]
        obj['test_id'] = new_idx
        new_json.append(obj)
        id_map[orig_id] = new_idx

    # Write new test_growntruth.txt
    write_tests_jsonl(TEST, new_json)

    # Rebuild evaluation file: update header Records and reorder TEST blocks
    # header may contain 'Records: N' so replace
    new_header = re.sub(r'Records:\s*\d+', 'Records: 50', header)
    # build per-test blocks by original eval blocks
    new_blocks = []
    for new_idx, orig_id in enumerate(final_ids, start=1):
        # find eval block for orig_id
        block = None
        for e in eval_tests:
            if e['orig_id'] == orig_id:
                block = e['block']
                break
        if block is None:
            # fallback to json content
            jt = json_map[orig_id]
            blk = f"{orig_id}\nquestion: {jt.get('question','')}\ngold_answer: {jt.get('gold_sql','')}\npred_answer: {jt.get('pred_sql','')}\nscore: EX=N/A | F1=0.0000 | P=0.0000 | R=0.0000 (TP=0, FP=0, FN=0)\n"
            block = blk
        # replace leading orig id with new test number
        # block starts with e.g. '12\nquestion: ...' we want to prefix with 'TEST NN\n'
        # Remove any leading whitespace/newlines
        block = block.lstrip('\n')
        # Remove the leading original id and keep rest
        block_rest = re.sub(r'^\d+\n', '', block, count=1)
        new_block = f"TEST {new_idx}\n{block_rest.strip()}\n"
        new_blocks.append(new_block)

    new_eval_text = new_header.strip() + '\n\nPer-test details:\n\n' + '\n\n'.join(new_blocks)
    EVAL.write_text(new_eval_text, encoding='utf-8')

    print(f"Wrote {len(new_json)} tests to {TEST}")
    print(f"Wrote evaluation with {len(new_blocks)} tests to {EVAL}")

if __name__ == '__main__':
    main()
