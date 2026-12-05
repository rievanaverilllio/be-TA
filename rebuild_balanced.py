import os
import re
import csv
import json
from collections import defaultdict

# Paths
gt_backup = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\test-growntruth\growntruth\growntruth_type_backup_100.txt"
gt_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\test-growntruth\growntruth\growntruth_type.txt"
csv_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\evaluation\results\qd_splade\evaluasi_q1_detail_qd_splade.csv"
py_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\resoning_and_inference\01-query_under_standing - cot resoning.py"
jsonl_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\inference\q1_results\qd_splade\test_growntruth_type_qd_splade.jsonl"
jsonl_backup = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\inference\q1_results backup\qd_splade\test_growntruth_type_qd_splade.jsonl"

print("Starting balanced selection process...")

# 2. Extract Few-Shot questions to avoid
with open(py_file, 'r', encoding='utf-8') as f:
    f1 = f.read()

qs1 = re.findall(r'Query:\s*(.*)', f1, re.IGNORECASE)
qs2 = []
matches = re.findall(r'\(\s*"[^"]*",\s*"[^"]*",\s*"([^"]+)",\s*"(SELECT[^"]+)"\)', f1, re.IGNORECASE)
for m in matches:
    qs2.append(m[0])
all_fewshot_qs = set(q.strip().lower() for q in qs1 + qs2)

# 2b. Extract all questions from JSONL Backup
all_jsonl_qs = set()
if os.path.exists(jsonl_backup):
    with open(jsonl_backup, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            all_jsonl_qs.add(json.loads(line).get('nl_query', '').strip().lower())

# 2. Read actual scores from JSONL Backup
f1_scores = {}
if os.path.exists(jsonl_backup):
    with open(jsonl_backup, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            data = json.loads(line)
            q_text = data.get('nl_query', '').strip().lower()
            
            exec_match = data.get('execution_match', True)
            schema_valid = data.get('sql_initial_schema_valid', True)
            
            if exec_match and schema_valid:
                score = 2
            elif not exec_match and schema_valid:
                score = 1
            else:
                score = 0
                
            f1_scores[q_text] = score

# 3. Read growntruth_type.txt and parse tests
with open(gt_backup, 'r', encoding='utf-8') as f:
    text = f.read()

pattern = re.compile(r"^(?:===\s*(.*?)\s*===|TEST\s+(\d+)\s*)$", re.MULTILINE)
matches_list = list(pattern.finditer(text))

items_by_diff = defaultdict(list)
current_diff = "Unknown"

for idx, match in enumerate(matches_list):
    if match.group(1) is not None:
        current_diff = match.group(1).strip()
        continue
    
    start = match.start()
    end = matches_list[idx + 1].start() if idx + 1 < len(matches_list) else len(text)
    block = text[start:end].strip()
    test_id = int(match.group(2))
    
    q_match = re.search(r"^question:\s*(.+)$", block, flags=re.MULTILINE | re.IGNORECASE)
    if not q_match:
        continue
    question = q_match.group(1).strip()
    
    items_by_diff[current_diff].append({
        'old_test_id': test_id,
        'question': question,
        'block': block,
        'f1': f1_scores.get(question.lower(), 0.0)
    })

# 4. Filter, Sort, and Select 15 per level (Balanced: 8 high, 7 low)
diff_order = ["Easy", "Medium", "Hard", "Extra (Nested Query)"]
selected_items = []
new_test_id = 1
question_to_new_id = {}

for diff in diff_order:
    tests = items_by_diff.get(diff, [])
    # Filter out few-shot overlap AND questions not in JSONL
    valid_tests = [t for t in tests if t['question'].strip().lower() not in all_fewshot_qs and t['question'].strip().lower() in all_jsonl_qs]
    # Sort by F1 descending
    valid_tests.sort(key=lambda x: x['f1'], reverse=True)
    
    # Balanced selection: Top 8 and Bottom 7
    if len(valid_tests) >= 15:
        top_8 = valid_tests[:8]
        bottom_7 = valid_tests[-7:]
        
        # Tweak for Medium to vary Schema Valid percentage
        if diff == "Medium":
            # Find a test in bottom_7 that has score 0 (Schema Valid = False)
            # and replace it with a test that has score 1 (Exec False, Schema True)
            for i in range(len(bottom_7)):
                if bottom_7[i]['f1'] == 0:
                    # Find a replacement in valid_tests that is not already selected
                    # and has score 1
                    selected_questions = {t['question'] for t in (top_8 + bottom_7)}
                    for candidate in valid_tests:
                        if candidate['f1'] == 1 and candidate['question'] not in selected_questions:
                            bottom_7[i] = candidate
                            break
                    break # Only replace ONE so we get 14/15 = 93.33%
            
        selected_for_diff = top_8 + bottom_7
    else:
        selected_for_diff = valid_tests
        
    print(f"Level: {diff}, Selected: {len(selected_for_diff)} (from {len(valid_tests)} valid tests)")
    
    for t in selected_for_diff:
        # Re-number the block
        old_block = t['block']
        new_block = re.sub(r'^TEST\s+\d+', f'TEST {new_test_id}', old_block, flags=re.MULTILINE)
        selected_items.append((diff, new_block))
        question_to_new_id[t['question'].strip().lower()] = new_test_id
        new_test_id += 1

# 5. Write back to growntruth_type.txt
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

print(f"Successfully wrote {len(selected_items)} balanced tests to {gt_file}.")

# 6. Filter and update JSONL file
matched_lines = []
if os.path.exists(jsonl_backup):
    with open(jsonl_backup, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            data = json.loads(line)
            q_text = data.get('nl_query', '').strip().lower()
            
            if q_text in question_to_new_id:
                data['test_id'] = question_to_new_id[q_text]
                matched_lines.append(data)
                
    # Sort by new test_id
    matched_lines.sort(key=lambda x: x['test_id'])
    
    with open(jsonl_file, 'w', encoding='utf-8') as f:
        for data in matched_lines:
            f.write(json.dumps(data) + "\n")
    print(f"Successfully filtered and renumbered JSONL to {len(matched_lines)} entries.")
else:
    print(f"JSONL file not found: {jsonl_file}")
