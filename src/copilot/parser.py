import ast
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {".venv", "venv", "__pycache__", ".git", "node_modules", "data"}


@dataclass
class Chunk:
    id: str
    file: str
    name: str
    kind: str
    start_line: int
    end_line: int
    docstring: str
    code: str


def _class_summary(node, source):
    header = source.splitlines()[node.lineno - 1].strip()
    doc = ast.get_docstring(node) or ""
    if doc:
        return f'{header}\n    """{doc}"""'
    return header


def _make_chunk(node, source, rel_path, name, kind):
    if kind == "class":
        code = _class_summary(node, source)
    else:
        code = ast.get_source_segment(source, node)
    return Chunk(
        id=f"{rel_path}::{name}",
        file=rel_path,
        name=name,
        kind=kind,
        start_line=node.lineno,
        end_line=node.end_lineno,
        docstring=ast.get_docstring(node) or "",
        code=code,
    )


def _collect(node, source, rel_path, chunks, parent=None):
    for child in node.body:
        if isinstance(child, ast.ClassDef):
            name = f"{parent}.{child.name}" if parent else child.name
            chunks.append(_make_chunk(child, source, rel_path, name, "class"))
            _collect(child, source, rel_path, chunks, parent=name)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{parent}.{child.name}" if parent else child.name
            kind = "method" if parent else "function"
            chunks.append(_make_chunk(child, source, rel_path, name, kind))

def _make_ids_unique(chunks):
    counts = {}
    for chunk in chunks:
        counts[chunk.id] = counts.get(chunk.id, 0) + 1
    for chunk in chunks:
        if counts[chunk.id] > 1:
            chunk.id = f"{chunk.id}@L{chunk.start_line}"

def parse_file(path, repo_root):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    rel_path = path.relative_to(repo_root).as_posix()
    chunks = []
    _collect(tree, source, rel_path, chunks)
    _make_ids_unique(chunks)
    return chunks


def parse_repo(repo_path):
    repo_path = Path(repo_path).resolve()
    chunks = []
    for path in sorted(repo_path.rglob("*.py")):
        relative_parts = path.relative_to(repo_path).parts
        if any(part in SKIP_DIRS for part in relative_parts):
            continue
        try:
            chunks.extend(parse_file(path, repo_path))
        except (SyntaxError, UnicodeDecodeError):
            print(f"Skipping {path} (could not parse)")
    return chunks


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "sample_repo"
    for chunk in parse_repo(target):
        print(f"{chunk.id} [{chunk.kind}] lines {chunk.start_line}-{chunk.end_line}")