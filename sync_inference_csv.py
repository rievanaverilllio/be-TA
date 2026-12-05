import json
import csv

jsonl_file = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\inference\q1_results\qd_splade\test_growntruth_type_qd_splade.jsonl"
csv_dest = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\inference\q1_results\qd_splade\q1_eval_qd_splade_20260826_234947.csv"

# 1. Read JSONL
rows = []
fieldnames = []
with open(jsonl_file, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip(): continue
        data = json.loads(line)
        if not fieldnames:
            fieldnames = list(data.keys())
        rows.append(data)

# 2. Write to CSV
with open(csv_dest, 'w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Successfully converted JSONL to CSV. Total rows: {len(rows)}")
