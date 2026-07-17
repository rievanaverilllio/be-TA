import sys
import re
import importlib.util
from pathlib import Path

# Paths
root_dir = Path(r"d:\Vann\TA (SKRIPSI)\Project\text2sql-cot")
script_path = root_dir / "resoning_and_inference" / "01-query_under_standing - cot resoning.py"
ground_truth_path = root_dir / "test-growntruth" / "growntruth" / "growntruth_type.txt"

# Import validate function
spec = importlib.util.spec_from_file_location("cot_reasoning", str(script_path))
cot_reasoning = importlib.util.module_from_spec(spec)
sys.modules["cot_reasoning"] = cot_reasoning
spec.loader.exec_module(cot_reasoning)

validate = cot_reasoning.validate_sql_schema_against_db_sql

# Parse the ground truth file
with open(ground_truth_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

tests = []
current_test = {}
for line in lines:
    line = line.strip()
    if line.startswith("TEST "):
        if current_test:
            tests.append(current_test)
        current_test = {"id": line.replace("TEST ", "").strip()}
    elif line.startswith("question:"):
        current_test["question"] = line.replace("question:", "").strip()
    elif line.startswith("answer:"):
        current_test["answer"] = line.replace("answer:", "").strip()

if current_test:
    tests.append(current_test)

print(f"Total questions loaded: {len(tests)}")

invalid_tests = []
for t in tests:
    sql = t.get("answer", "")
    if not sql:
        continue
    is_valid, violations = validate(sql)
    if not is_valid:
        invalid_tests.append({
            "test_id": t["id"],
            "question": t["question"],
            "sql": sql,
            "violations": violations
        })

print(f"\nTotal Invalid SQL queries: {len(invalid_tests)}\n")
for it in invalid_tests:
    print(f"TEST {it['test_id']}")
    print(f"Question: {it['question']}")
    print(f"SQL: {it['sql']}")
    print(f"Violations:")
    for v in it['violations']:
        print(f"  - {v}")
    print("-" * 40)
