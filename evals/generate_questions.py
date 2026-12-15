import json
import random
import time
from pathlib import Path

from copilot.indexer import load_chunks
from copilot.llm import generate

OUT_PATH = Path(__file__).parent / "questions.json"
NUM_QUESTIONS = 30
SEED = 42


def eligible(chunk):
    short_name = chunk.name.split(".")[-1]
    return (
        chunk.kind in ("function", "method")
        and chunk.docstring
        and not short_name.startswith("_")
        and 200 <= len(chunk.code) <= 2500
    )


def make_prompt(chunk):
    return (
        "Below is a function from a Python library. Write ONE question that a "
        "developer new to this codebase might ask, which this function answers.\n"
        "Rules: do not use the function's name or any identifier from its code; "
        "use plain everyday words; reply with the question only.\n\n"
        f"{chunk.code}"
    )


def load_existing():
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text(encoding="utf-8"))
    return []


def main():
    chunks = [c for c in load_chunks() if eligible(c)]
    random.seed(SEED)
    picked = random.sample(chunks, min(NUM_QUESTIONS, len(chunks)))

    questions = load_existing()
    done = {q["expected_id"] for q in questions}

    for number, chunk in enumerate(picked, start=1):
        if chunk.id in done:
            continue
        print(f"{number}/{len(picked)}  asking Gemma...")
        try:
            question = generate(make_prompt(chunk)).strip().strip('"')
        except Exception as error:
            print(f"{number}/{len(picked)}  skipped ({error})")
            continue
        questions.append({"question": question, "expected_id": chunk.id})
        print(f"{number}/{len(picked)}  {question}")
        OUT_PATH.write_text(json.dumps(questions, indent=2), encoding="utf-8")
        time.sleep(2.5)

    print(f"\nSaved {len(questions)} questions to {OUT_PATH}")


if __name__ == "__main__":
    main()