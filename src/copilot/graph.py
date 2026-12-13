import ast
import json

import networkx as nx

from copilot import config
from copilot.parser import parse_repo


def _called_names(code):
    names = set()
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def build_graph(chunks):
    graph = nx.DiGraph()
    by_simple_name = {}

    for chunk in chunks:
        graph.add_node(
            chunk.id,
            name=chunk.name,
            kind=chunk.kind,
            file=chunk.file,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
        )
        simple_name = chunk.name.split(".")[-1]
        by_simple_name.setdefault(simple_name, []).append(chunk.id)

    for chunk in chunks:
        if "." in chunk.name:
            parent_name = chunk.name.rsplit(".", 1)[0]
            parent_id = f"{chunk.file}::{parent_name}"
            if parent_id in graph:
                graph.add_edge(parent_id, chunk.id, relation="contains")

        if chunk.kind in ("function", "method"):
            for called in _called_names(chunk.code):
                for target_id in by_simple_name.get(called, []):
                    if target_id != chunk.id:
                        graph.add_edge(chunk.id, target_id, relation="calls")

    return graph


def save_graph(graph, path=config.GRAPH_PATH):
    data = {
        "nodes": [{"id": n, **attrs} for n, attrs in graph.nodes(data=True)],
        "edges": [
            {"source": u, "target": v, **attrs}
            for u, v, attrs in graph.edges(data=True)
        ],
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_graph(path=config.GRAPH_PATH):
    data = json.loads(path.read_text(encoding="utf-8"))
    graph = nx.DiGraph()
    for node in data["nodes"]:
        attrs = {k: v for k, v in node.items() if k != "id"}
        graph.add_node(node["id"], **attrs)
    for edge in data["edges"]:
        attrs = {k: v for k, v in edge.items() if k not in ("source", "target")}
        graph.add_edge(edge["source"], edge["target"], **attrs)
    return graph


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "sample_repo"
    graph = build_graph(parse_repo(target))
    save_graph(graph)
    for source, dest, attrs in graph.edges(data=True):
        print(f"{source} --{attrs['relation']}--> {dest}")