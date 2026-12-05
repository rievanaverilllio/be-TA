import json
import re

# 1. Read growntruth_type.txt to get the 60 questions and their new test_ids
gt_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\test-growntruth\growntruth\growntruth_type.txt"
with open(gt_file, 'r', encoding='utf-8') as f:
    text = f.read()

pattern = re.compile(r"^TEST\s+(\d+)\s*$.*?^question:\s*(.+?)$", re.MULTILINE | re.DOTALL | re.IGNORECASE)
matches = pattern.finditer(text)

question_to_new_id = {}
for match in matches:
    test_id = int(match.group(1))
    q_text = match.group(2).strip().lower()
    question_to_new_id[q_text] = test_id

print(f"Loaded {len(question_to_new_id)} questions from growntruth_type.txt")

# 2. Read the JSONL file
jsonl_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\inference\q1_results\qd_splade\test_growntruth_type_qd_splade.jsonl"
matched_lines = []

with open(jsonl_file, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip(): continue
        data = json.loads(line)
        q_text = data.get('nl_query', '').strip().lower()
        
        if q_text in question_to_new_id:
            # Update test_id
            data['test_id'] = question_to_new_id[q_text]
            matched_lines.append(data)

print(f"Matched {len(matched_lines)} entries in the JSONL file.")

# 3. Sort by new test_id
matched_lines.sort(key=lambda x: x['test_id'])

# 4. Write back to the JSONL file
with open(jsonl_file, 'w', encoding='utf-8') as f:
    for data in matched_lines:
        f.write(json.dumps(data) + "\n")

print(f"Successfully wrote {len(matched_lines)} filtered tests back to {jsonl_file}.")
