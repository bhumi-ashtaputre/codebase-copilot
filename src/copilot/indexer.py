import json
from dataclasses import asdict

import chromadb
from sentence_transformers import SentenceTransformer

from copilot import config
from copilot.graph import build_graph, save_graph
from copilot.parser import Chunk, parse_repo

COLLECTION_NAME = "code_chunks"
CHUNKS_PATH = config.DATA_DIR / "chunks.json"

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def chunk_to_text(chunk):
    if config.EMBED_CODE:
        return f"{chunk.kind} {chunk.name}\n{chunk.docstring}\n{chunk.code}"
    if chunk.docstring:
        return f"{chunk.kind} {chunk.name}\n{chunk.docstring}"
    return f"{chunk.kind} {chunk.name}\n{chunk.code[:500]}"


def build_chroma(chunks):
    texts = [chunk_to_text(c) for c in chunks]
    embeddings = get_model().encode(texts, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )
    collection.add(
        ids=[c.id for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "file": c.file,
                "name": c.name,
                "kind": c.kind,
                "start_line": c.start_line,
                "end_line": c.end_line,
            }
            for c in chunks
        ],
    )


def build_index(repo_path):
    chunks = parse_repo(repo_path)
    CHUNKS_PATH.write_text(
        json.dumps([asdict(c) for c in chunks], indent=2), encoding="utf-8"
    )
    save_graph(build_graph(chunks))
    build_chroma(chunks)
    return chunks


def load_chunks():
    data = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return [Chunk(**d) for d in data]


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "sample_repo"
    chunks = build_index(target)
    print(f"Indexed {len(chunks)} chunks")

    query = "how do I check a password?"
    query_vec = get_model().encode([query], normalize_embeddings=True).tolist()
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    results = collection.query(query_embeddings=query_vec, n_results=3)
    print(f"Top matches for: {query}")
    for chunk_id in results["ids"][0]:
        print(" ", chunk_id)