import json
import re

from copilot.llm import generate
from copilot.retriever import Retriever

MAX_STEPS = 5

SYSTEM_PROMPT = """You are a code assistant exploring a Python codebase to answer a question.
You can use these tools, one per turn. Reply with ONE JSON object and nothing else.

{"action": "search", "query": "<words to search for>"}
    Find code related to a topic. Returns chunk ids with short descriptions.
{"action": "read", "id": "<chunk id>"}
    Read the full code of one chunk.
{"action": "neighbors", "id": "<chunk id>"}
    List chunks that this chunk calls, contains, or is called by.
{"action": "answer", "text": "<final answer>"}
    Finish. Use ONLY code you have read. Name the files and functions you relied on.

Read the code before answering. If the code does not contain the answer, say so."""


def parse_action(text):
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1], strict=False)
    except json.JSONDecodeError:
        return None


class Agent:
    def __init__(self, retriever=None):
        self.retriever = retriever or Retriever()
        self.sources = []

    def _search(self, query):
        results = self.retriever.search(query, top_k=3, expand=False)
        lines = []
        for item in results:
            c = item["chunk"]
            summary = c.docstring or c.code.splitlines()[0]
            lines.append(f"{c.id} [{c.kind}] - {summary}")
        return "\n".join(lines) or "No results."

    def _read(self, chunk_id):
        chunk = self.retriever.chunks.get(chunk_id)
        if chunk is None:
            return f"Unknown id: {chunk_id}"
        if chunk_id not in self.sources:
            self.sources.append(chunk_id)
        return f"{chunk.file} lines {chunk.start_line}-{chunk.end_line}\n{chunk.code}"

    def _neighbors(self, chunk_id):
        graph = self.retriever.graph
        if chunk_id not in graph:
            return f"Unknown id: {chunk_id}"
        lines = []
        for target in graph.successors(chunk_id):
            relation = graph[chunk_id][target]["relation"]
            lines.append(f"{chunk_id} --{relation}--> {target}")
        for source in graph.predecessors(chunk_id):
            relation = graph[source][chunk_id]["relation"]
            lines.append(f"{source} --{relation}--> {chunk_id}")
        return "\n".join(lines) or "No links."

    def run(self, question, verbose=True):
        self.sources = []
        transcript = f"QUESTION: {question}\n"

        for step in range(1, MAX_STEPS + 1):
            reply = generate(
                f"{SYSTEM_PROMPT}\n\n{transcript}\nYour next action (JSON only):"
            )
            action = parse_action(reply)
            if action is None:
                transcript += "\nYour last reply was not valid JSON. Reply with one JSON object only.\n"
                continue

            kind = action.get("action")
            if kind == "answer":
                return action.get("text", ""), self.sources

            if kind == "search":
                detail = action.get("query", question)
                observation = self._search(detail)
            elif kind == "read":
                detail = action.get("id", "")
                observation = self._read(detail)
            elif kind == "neighbors":
                detail = action.get("id", "")
                observation = self._neighbors(detail)
            else:
                detail = ""
                observation = "Unknown action. Use search, read, neighbors, or answer."

            if verbose:
                print(f"[step {step}] {kind}: {detail}")
            transcript += f"\nACTION: {json.dumps(action)}\nRESULT:\n{observation}\n"

        final = generate(
            f"{SYSTEM_PROMPT}\n\n{transcript}\n"
            "You are out of steps. Give your final answer now, in plain text, "
            "using only the code you have read."
        )
        return final, self.sources


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "What happens when a user registers?"
    text, sources = Agent().run(question)
    print("\n" + text)
    print("\nRead:", ", ".join(sources) or "nothing")