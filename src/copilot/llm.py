import time

from google import genai

from copilot import config

MAX_RETRIES = 4

_client = None


def get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def build_prompt(question, results):
    blocks = []
    for item in results:
        c = item["chunk"]
        blocks.append(
            f"### {c.file} :: {c.name} (lines {c.start_line}-{c.end_line})\n{c.code}"
        )
    context = "\n\n".join(blocks)
    return (
        "You are a code assistant. Answer the question using ONLY the code below. "
        "Mention the file and function names you rely on. "
        "If the code does not contain the answer, say so.\n\n"
        f"CODE:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
    )


def _is_temporary(error):
    text = str(error).lower()
    signs = (
        "503",
        "429",
        "unavailable",
        "high demand",
        "quota",
        "rate limit",
        "resource_exhausted",
    )
    return any(sign in text for sign in signs)


def generate(prompt):
    for attempt in range(MAX_RETRIES + 1):
        try:
            interaction = get_client().interactions.create(
                model=config.GEMINI_MODEL, input=prompt
            )
            return interaction.output_text
        except Exception as error:
            if attempt == MAX_RETRIES or not _is_temporary(error):
                raise
            wait = 2 ** (attempt + 1)
            print(f"Model busy, retrying in {wait}s...")
            time.sleep(wait)


def answer(question, results):
    return generate(build_prompt(question, results))


if __name__ == "__main__":
    import sys

    from copilot.retriever import Retriever

    question = " ".join(sys.argv[1:]) or "how does login work?"
    results = Retriever().search(question, top_k=3)
    print(answer(question, results))