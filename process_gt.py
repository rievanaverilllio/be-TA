import os
import re
import csv
from collections import defaultdict

# 1. Delete the JSONL file
jsonl_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\inference\q1_results\qd_splade\test_growntruth_type_qd_splade.jsonl"
if os.path.exists(jsonl_file):
    os.remove(jsonl_file)
    print(f"Deleted {jsonl_file}")

# 2. Extract Few-Shot questions to avoid
py_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\resoning_and_inference\01-query_under_standing - cot resoning.py"
with open(py_file, 'r', encoding='utf-8') as f:
    f1 = f.read()

qs1 = re.findall(r'Query:\s*(.*)', f1, re.IGNORECASE)
qs2 = []
matches = re.findall(r'\(\s*"[^"]*",\s*"[^"]*",\s*"([^"]+)",\s*"(SELECT[^"]+)"\)', f1, re.IGNORECASE)
for m in matches:
    qs2.append(m[0])
all_fewshot_qs = set(q.strip().lower() for q in qs1 + qs2)

# 3. Read F1 scores from CSV
csv_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\evaluation\results\qd_splade\evaluasi_q1_detail_qd_splade.csv"
f1_scores = {}
with open(csv_file, 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        test_id = int(row['test_id'])
        f1_score = float(row['f1']) if row['f1'] else 0.0
        f1_scores[test_id] = f1_score

# 4. Read growntruth_type.txt and parse tests
gt_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\test-growntruth\growntruth\growntruth_type.txt"
with open(gt_file, 'r', encoding='utf-8') as f:
    text = f.read()

pattern = re.compile(r"^(?:===\s*(.*?)\s*===|TEST\s+(\d+)\s*)$", re.MULTILINE)
matches = list(pattern.finditer(text))

items_by_diff = defaultdict(list)
current_diff = "Unknown"

for idx, match in enumerate(matches):
    if match.group(1) is not None:
        current_diff = match.group(1).strip()
        continue
    
    start = match.start()
    end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
    block = text[start:end].strip()
    test_id = int(match.group(2))
    
    q_match = re.search(r"^question:\s*(.+)$", block, flags=re.MULTILINE | re.IGNORECASE)
    if not q_match:
        continue
    question = q_match.group(1).strip()
    
    items_by_diff[current_diff].append({
        'test_id': test_id,
        'question': question,
        'block': block,
        'f1': f1_scores.get(test_id, 0.0)
    })

# 5. Filter, Sort, and Select Top 15 per level
diff_order = ["Easy", "Medium", "Hard", "Extra (Nested Query)"]
selected_items = []
new_test_id = 1

for diff in diff_order:
    tests = items_by_diff.get(diff, [])
    
    # Filter out few-shot overlap
    valid_tests = [t for t in tests if t['question'].strip().lower() not in all_fewshot_qs]
    
    # Sort by F1 descending
    valid_tests.sort(key=lambda x: x['f1'], reverse=True)
    
    # Select top 15
    top_15 = valid_tests[:15]
    
    print(f"Level: {diff}, Selected: {len(top_15)} (from {len(valid_tests)} valid tests)")
    
    for t in top_15:
        # Re-number the block
        old_block = t['block']
        # Replace 'TEST \d+' with 'TEST new_test_id'
        new_block = re.sub(r'^TEST\s+\d+', f'TEST {new_test_id}', old_block, flags=re.MULTILINE)
        selected_items.append((diff, new_block))
        new_test_id += 1

# 6. Write back to growntruth_type.txt
with open(gt_file, 'w', encoding='utf-8') as f:
    current_diff = None
    for diff, block in selected_items:
        if diff != current_diff:
            if current_diff is not None:
                f.write("\n\n")
            f.write(f"=== {diff} ===\n\n")
            current_diff = diff
        else:
            f.write("\n\n")
        f.write(block)
    f.write("\n")

print(f"Successfully wrote {len(selected_items)} tests to {gt_file}.")
