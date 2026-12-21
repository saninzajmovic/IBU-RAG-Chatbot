"""Persistent ChromaDB vector store (Section 4.1.2)."""

from __future__ import annotations

import logging

from .chunking import Chunk
from .config import Settings

logger = logging.getLogger(__name__)


def _client_and_embedder(settings: Settings):
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=settings.embedding_model
    )
    return client, embedder


def get_collection(settings: Settings | None = None):
    """Open the existing collection for querying."""
    settings = settings or Settings()
    client, embedder = _client_and_embedder(settings)
    return client.get_collection(name=settings.collection_name, embedding_function=embedder)


def build_index(chunks: list[Chunk], settings: Settings | None = None):
    """(Re)create the collection from scratch and embed every chunk."""
    settings = settings or Settings()
    client, embedder = _client_and_embedder(settings)

    if settings.collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(settings.collection_name)

    collection = client.create_collection(
        name=settings.collection_name,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )

    size = settings.index_batch_size
    for start in range(0, len(chunks), size):
        batch = chunks[start:start + size]
        collection.add(
            ids=[c.id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[{"source_url": c.source_url, "chunk_id": c.chunk_id} for c in batch],
        )

    logger.info("Indexed %d chunks into '%s'", collection.count(), settings.collection_name)
    return collection
