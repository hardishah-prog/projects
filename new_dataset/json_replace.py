import json

# Files
MAIN_JSON = "logical_main.json"
HINTS_JSON = "logical_hints.json"
OUTPUT_JSON = "logical_reasoning_updated.json"

# Load main dataset
with open(MAIN_JSON, "r", encoding="utf-8") as f:
    questions = json.load(f)

# Load generated hints
with open(HINTS_JSON, "r", encoding="utf-8") as f:
    hints_data = json.load(f)

# Create lookup dictionary
hint_lookup = {
    item["id"]: item["hint"]
    for item in hints_data
}

updated_count = 0

for question in questions:
    qid = question.get("id")

    if qid in hint_lookup:
        question["hint"] = hint_lookup[qid]
        updated_count += 1

# Save updated file
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(questions, f, indent=2, ensure_ascii=False)

print(f"Updated {updated_count} hints.")
print(f"Saved to {OUTPUT_JSON}")