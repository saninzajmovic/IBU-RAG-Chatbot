"""The full question-answering pipeline: retrieve, re-rank, generate."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings
from .generation import FALLBACK_ANSWER, Generator, build_context, build_messages, split_reasoning
from .retrieval import RetrievedChunk, Retriever


@dataclass
class RAGResponse:
    question: str
    answer: str
    reasoning: str = ""
    chunks: list[RetrievedChunk] = field(default_factory=list)

    @property
    def contexts(self) -> list[str]:
        return [chunk.text for chunk in self.chunks]

    @property
    def sources(self) -> list[str]:
        return list(dict.fromkeys(chunk.source_url for chunk in self.chunks))


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, retriever: Retriever | None = None,
                 generator: Generator | None = None):
        self.settings = settings or Settings()
        self.retriever = retriever or Retriever(self.settings)
        self.generator = generator or Generator(self.settings)

    def ask(self, question: str, initial_k: int | None = None, top_n: int | None = None) -> RAGResponse:
        chunks = self.retriever.retrieve(question, initial_k=initial_k, top_n=top_n)
        if not chunks:
            return RAGResponse(question=question, answer=FALLBACK_ANSWER)

        raw = self.generator.generate(build_messages(question, build_context(chunks)))
        reasoning, answer = split_reasoning(raw)
        return RAGResponse(question=question, answer=answer, reasoning=reasoning, chunks=chunks)
