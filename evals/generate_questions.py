import json
import random
import sys
import time
from pathlib import Path

from copilot.indexer import load_chunks
from copilot.llm import generate

HERE = Path(__file__).parent
NUM_QUESTIONS = 30

MODES = {
    "plain": {
        "seed": 42,
        "out": HERE / "questions.json",
        "rules": (
            "do not use the function's name or any identifier from its code; "
            "use plain everyday words"
        ),
    },
    "natural": {
        "seed": 7,
        "out": HERE / "questions_natural.json",
        "rules": (
            "write it the way a developer would type it into a search box; "
            "technical terms from the library are fine, "
            "but do not use the function's exact name"
        ),
    },
}


def eligible(chunk):
    short_name = chunk.name.split(".")[-1]
    return (
        chunk.kind in ("function", "method")
        and chunk.docstring
        and not short_name.startswith("_")
        and "@L" not in chunk.id
        and 200 <= len(chunk.code) <= 2500
    )


def make_prompt(chunk, rules):
    return (
        "Below is a function from a Python library. Write ONE question that a "
        "developer new to this codebase might ask, which this function answers.\n"
        f"Rules: {rules}; reply with the question only.\n\n"
        f"{chunk.code}"
    )


def load_existing(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def main(mode):
    config = MODES[mode]
    out_path = config["out"]

    chunks = [c for c in load_chunks() if eligible(c)]
    random.seed(config["seed"])
    picked = random.sample(chunks, min(NUM_QUESTIONS, len(chunks)))

    questions = load_existing(out_path)
    done = {q["expected_id"] for q in questions}

    for number, chunk in enumerate(picked, start=1):
        if chunk.id in done:
            continue
        print(f"{number}/{len(picked)}  asking Gemma...")
        try:
            question = generate(make_prompt(chunk, config["rules"])).strip().strip('"')
        except Exception as error:
            print(f"{number}/{len(picked)}  skipped ({error})")
            continue
        questions.append({"question": question, "expected_id": chunk.id})
        print(f"{number}/{len(picked)}  {question}")
        out_path.write_text(json.dumps(questions, indent=2), encoding="utf-8")
        time.sleep(2.5)

    print(f"\nSaved {len(questions)} questions to {out_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "plain"
    if mode not in MODES:
        print(f"Unknown mode '{mode}'. Use: {', '.join(MODES)}")
        sys.exit(1)
    main(mode)