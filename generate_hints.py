
import json
import time
from pathlib import Path

from ollama import chat

# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = "gemma4:e2b"

DATASET_ROOT = Path("dataset")

CATEGORIES = [
    "pattern_recognition",
    "spatial_awareness",
    "logical_reasoning",
    "analytical_reasoning"
]

# Change to None for full dataset
TEST_LIMIT = 2


# ============================================================
# GENERATE HINT
# ============================================================

def generate_hint(image_path: str, question: dict) -> str:

    prompt = f"""
Analyze this cognitive assessment image.

Category: {question.get("cognitive_category", "")}

Topic: {question.get("topic", "")}

Question:
{question.get("question_text", "")}

Generate ONE short hint.

Rules:
- Do not reveal the answer
- Do not mention option letters
- Maximum 15 words
- Hint should guide reasoning strategy only
"""

    print("\nSending request to Gemma Vision...")

    stream = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [image_path]
            }
        ],
        stream=True
    )

    hint = ""

    print("\nModel Output:")
    print("-" * 60)

    for chunk in stream:

        content = chunk["message"]["content"]

        hint += content

        print(content, end="", flush=True)

    print("\n" + "-" * 60)

    return hint.strip()


# ============================================================
# PROCESS CATEGORY
# ============================================================

def process_category(category_name: str):

    category_dir = DATASET_ROOT / category_name

    questions_file = category_dir / "questions.json"

    output_file = category_dir / "hints.json"

    if not questions_file.exists():

        print(f"\nMissing file: {questions_file}")

        return

    print("\n" + "=" * 80)
    print(f"PROCESSING CATEGORY: {category_name}")
    print("=" * 80)

    with open(questions_file, "r", encoding="utf-8") as f:

        questions = json.load(f)

    if TEST_LIMIT:

        questions = questions[:TEST_LIMIT]

    total = len(questions)

    print(f"Questions Found: {total}")

    hints = []

    for idx, question in enumerate(questions, start=1):

        image_local = question.get("image_local")

        if not image_local:

            print(f"\n[{idx}/{total}] No image found")

            continue

        image_path = DATASET_ROOT / image_local

        if not image_path.exists():

            print(
                f"\n[{idx}/{total}] Missing image:\n"
                f"{image_path}"
            )

            continue

        print("\n")
        print("=" * 80)
        print(f"[{idx}/{total}] PROCESSING QUESTION")
        print("=" * 80)

        print(f"ID       : {question.get('id')}")
        print(f"Category : {question.get('cognitive_category')}")
        print(f"Topic    : {question.get('topic')}")
        print(f"Image    : {image_path}")

        start_time = time.time()

        try:

            hint = generate_hint(
                str(image_path),
                question
            )

            elapsed = time.time() - start_time

            hints.append(
                {
                    "id": question["id"],
                    "hint": hint
                }
            )

            # Save after every successful generation
            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    hints,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

            print("\nRESULT")
            print("-" * 60)
            print(hint)
            print("-" * 60)

            print(
                f"\nCompleted in "
                f"{elapsed:.2f} seconds"
            )

        except Exception as e:

            print(
                f"\nERROR processing "
                f"{question.get('id')}"
            )

            print(str(e))

    print("\n")
    print("=" * 80)
    print(f"FINISHED CATEGORY: {category_name}")
    print("=" * 80)

    print(f"Output File : {output_file}")
    print(f"Hints Saved : {len(hints)}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n")
    print("=" * 80)
    print("GEMMA 4 E2B HINT GENERATION")
    print("=" * 80)

    start = time.time()

    for category in CATEGORIES:

        process_category(category)

    total_time = time.time() - start

    print("\n")
    print("=" * 80)
    print("ALL CATEGORIES COMPLETED")
    print("=" * 80)

    print(
        f"Total Runtime: "
        f"{total_time:.2f} seconds"
    )

