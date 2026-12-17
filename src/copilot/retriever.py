import re

import chromadb
from rank_bm25 import BM25Okapi

from copilot import config
from copilot.graph import load_graph
from copilot.indexer import COLLECTION_NAME, get_model, load_chunks


def tokenize(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(rank_lists, k=60):
    scores = {}
    for ranking in rank_lists:
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + position)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self):
        self.chunks = {c.id: c for c in load_chunks()}
        self.ids = list(self.chunks)
        self.graph = load_graph()

        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.collection = client.get_collection(COLLECTION_NAME)

        corpus = [
            tokenize(f"{c.name} {c.docstring} {c.code}")
            for c in self.chunks.values()
        ]
        self.bm25 = BM25Okapi(corpus)

    def vector_search(self, query, n):
        vec = get_model().encode([query], normalize_embeddings=True).tolist()
        result = self.collection.query(
            query_embeddings=vec, n_results=min(n, len(self.ids))
        )
        return result["ids"][0]

    def keyword_search(self, query, n):
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.ids, scores), key=lambda pair: pair[1], reverse=True)
        return [chunk_id for chunk_id, score in ranked[:n] if score > 0]

    def related(self, chunk_id):
        return set(self.graph.successors(chunk_id)) | set(
            self.graph.predecessors(chunk_id)
        )

    def search(
        self,
        query,
        top_k=config.TOP_K,
        expand=True,
        expand_from=2,
        max_neighbors=2,
    ):
        pool = top_k * 2
        fused = reciprocal_rank_fusion(
            [self.vector_search(query, pool), self.keyword_search(query, pool)]
        )
        top = fused[:top_k]
        results = [{"chunk": self.chunks[i], "reason": "direct match"} for i in top]

        if expand:
            seen = set(top)
            position = {chunk_id: place for place, chunk_id in enumerate(fused)}
            for chunk_id in top[:expand_from]:
                neighbors = sorted(
                    self.related(chunk_id),
                    key=lambda n: (position.get(n, len(fused)), n),
                )
                added = 0
                for neighbor in neighbors:
                    if added >= max_neighbors:
                        break
                    if neighbor in self.chunks and neighbor not in seen:
                        seen.add(neighbor)
                        added += 1
                        results.append(
                            {
                                "chunk": self.chunks[neighbor],
                                "reason": f"linked to {chunk_id}",
                            }
                        )
        return results


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]) or "how does login work?"
    for item in Retriever().search(query, top_k=2):
        print(f"{item['chunk'].id}  [{item['reason']}]")