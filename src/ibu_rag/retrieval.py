"""Two-stage retrieval (Section 4.2.1 - 4.2.2).

Stage 1: the bi-encoder vector search in ChromaDB returns ``initial_k`` candidates.
Stage 2: a cross-encoder scores each (question, passage) pair jointly and only
the best ``top_n`` passages are kept.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings


@dataclass
class RetrievedChunk:
    text: str
    source_url: str
    chunk_id: int
    rerank_score: float


class Retriever:
    def __init__(self, settings: Settings | None = None, collection=None, reranker=None):
        self.settings = settings or Settings()
        if collection is None:
            from .indexing import get_collection

            collection = get_collection(self.settings)
        if reranker is None:
            from sentence_transformers import CrossEncoder

            reranker = CrossEncoder(self.settings.reranker_model)
        self.collection = collection
        self.reranker = reranker

    def retrieve(self, question: str, initial_k: int | None = None, top_n: int | None = None) -> list[RetrievedChunk]:
        initial_k = initial_k or self.settings.initial_k
        top_n = top_n or self.settings.top_n

        results = self.collection.query(
            query_texts=[question], n_results=initial_k, include=["documents", "metadatas"]
        )
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        if not documents:
            return []

        scores = self.reranker.predict([(question, doc) for doc in documents])
        candidates = [
            RetrievedChunk(
                text=doc,
                source_url=meta.get("source_url", ""),
                chunk_id=meta.get("chunk_id", -1),
                rerank_score=float(score),
            )
            for doc, meta, score in zip(documents, metadatas, scores)
        ]
        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        return candidates[:top_n]
