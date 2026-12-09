"""Persistent vector indexing and source-aware retrieval."""

from src.indexing.index_manager import IndexManager, IndexPersistenceError
from src.indexing.retriever import RetrievedChunk, Retriever
from src.indexing.vector_store import (
    VectorSearchResult,
    VectorStore,
    VectorStoreError,
)

__all__ = [
    "IndexManager",
    "IndexPersistenceError",
    "RetrievedChunk",
    "Retriever",
    "VectorSearchResult",
    "VectorStore",
    "VectorStoreError",
]
