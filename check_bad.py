import json
import os

jsonl_backup = r"d:\Vann\TA (SKRIPSI)\Project\text2sql-runtime\BE-text2sql\q1_journal\inference\q1_results backup\qd_splade\test_growntruth_type_qd_splade.jsonl"

with open(jsonl_backup, 'r', encoding='utf-8') as f:
    items = [json.loads(line) for line in f if line.strip()]

medium = [i for i in items if i['difficulty_type'] == 'Medium']
bad = [i for i in medium if not i.get('execution_match', True) or not i.get('sql_initial_schema_valid', True)]

print(f"Total Medium: {len(medium)}")
print(f"Bad Medium: {len(bad)}")
for b in bad:
    print(f"ID: {b['test_id']} - Exec Match: {b.get('execution_match')} - Schema Valid: {b.get('sql_initial_schema_valid')}")
