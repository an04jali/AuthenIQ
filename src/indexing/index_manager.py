"""Persistent FAISS index plus source-aware chunk metadata."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Sequence
from uuid import uuid4

import numpy as np

from src.core.config import PROJECT_ROOT, load_project_config
from src.core.schemas import TextChunk
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.vector_store import VectorStore, VectorStoreError


_FORMAT_VERSION = 1


class IndexPersistenceError(RuntimeError):
    """Raised when the on-disk index is missing, corrupt, or incompatible."""


class IndexManager:
    """Manage aligned FAISS vectors and JSON ``TextChunk`` metadata.

    Each save writes a complete generation, then atomically replaces a small
    ``CURRENT.json`` pointer. A crash during writing leaves the prior committed
    generation usable; the index and metadata are never selected separately.
    Flat indexes are append-only, so document removal/replacement compacts the
    in-memory index using retained vectors without re-running the embedder.
    """

    def __init__(self, directory: str | Path | None = None) -> None:
        if directory is None:
            relative = load_project_config()["settings"]["storage"]["index_dir"]
            directory = PROJECT_ROOT / relative
        self.directory = Path(directory).expanduser().resolve()
        self.manifest_path = self.directory / "CURRENT.json"
        self.store = VectorStore()
        self._chunks: dict[str, TextChunk] = {}

    @property
    def count(self) -> int:
        return self.store.count

    @property
    def dimension(self) -> int | None:
        return self.store.dimension

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return self.store.chunk_ids

    def get_chunk(self, chunk_id: str) -> TextChunk | None:
        """Return metadata for a chunk, if it is present in the index."""
        return self._chunks.get(chunk_id)

    def chunks_in_index_order(self) -> list[TextChunk]:
        """Return metadata aligned to FAISS vector positions."""
        return [self._chunks[chunk_id] for chunk_id in self.store.chunk_ids]

    @staticmethod
    def _validate_aligned(
        chunks: Sequence[TextChunk], embeddings: EmbeddingBatch
    ) -> list[TextChunk]:
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of TextChunk objects.")
        if not isinstance(embeddings, EmbeddingBatch):
            raise TypeError("embeddings must be an EmbeddingBatch.")
        chunk_list = list(chunks)
        for index, chunk in enumerate(chunk_list):
            if not isinstance(chunk, TextChunk):
                raise TypeError(f"chunks[{index}] must be a TextChunk.")
        if len(chunk_list) != len(embeddings.chunk_ids):
            raise ValueError("Chunk metadata and embedding counts do not match.")
        actual_ids = tuple(chunk.chunk_id for chunk in chunk_list)
        if actual_ids != embeddings.chunk_ids:
            raise ValueError(
                "Chunk metadata order must match EmbeddingBatch.chunk_ids exactly."
            )
        if len(set(actual_ids)) != len(actual_ids):
            raise ValueError("Chunk metadata contains duplicate chunk IDs.")
        return chunk_list

    def _commit(
        self, store: VectorStore, chunks: dict[str, TextChunk]
    ) -> None:
        self._persist_state(store, chunks)
        self.store = store
        self._chunks = chunks

    def add(
        self, chunks: Sequence[TextChunk], embeddings: EmbeddingBatch
    ) -> list[int]:
        """Append a batch, persist it, and return stable vector positions."""
        chunk_list = self._validate_aligned(chunks, embeddings)
        if not chunk_list:
            if embeddings.vectors.shape[0] != 0:
                raise ValueError("Empty metadata cannot accompany embedding rows.")
            return []

        previous_dimension = self.store.dimension
        previous_ids = self.store.chunk_ids
        previous_vectors = self.store.vectors()
        positions = self.store.add(embeddings)
        candidate_chunks = dict(self._chunks)
        candidate_chunks.update(
            {chunk.chunk_id: chunk for chunk in chunk_list}
        )
        try:
            self._persist_state(self.store, candidate_chunks)
        except Exception:
            # Roll back the in-memory append if the paired on-disk generation
            # could not be committed. This slow path only runs on persistence
            # failure; successful additions remain append-only in FAISS.
            restored = VectorStore(dimension=previous_dimension)
            if previous_ids:
                restored.add(
                    EmbeddingBatch(
                        chunk_ids=previous_ids,
                        vectors=previous_vectors,
                    )
                )
            self.store = restored
            raise
        self._chunks = candidate_chunks
        return positions

    def add_document(
        self, chunks: Sequence[TextChunk], embeddings: EmbeddingBatch
    ) -> list[int]:
        """Append chunks belonging to one previously unseen document."""
        chunk_list = self._validate_aligned(chunks, embeddings)
        document_ids = {chunk.document_id for chunk in chunk_list}
        if len(document_ids) > 1:
            raise ValueError("add_document expects chunks from one document.")
        if document_ids and any(
            existing.document_id in document_ids for existing in self._chunks.values()
        ):
            document_id = next(iter(document_ids))
            raise ValueError(f"Document already exists in index: '{document_id}'.")
        return self.add(chunk_list, embeddings)

    def update_document(
        self, document_id: str, chunks: Sequence[TextChunk], embeddings: EmbeddingBatch
    ) -> list[int]:
        """Replace a document's chunks, retaining vectors for other documents."""
        chunk_list = self._validate_aligned(chunks, embeddings)
        if any(chunk.document_id != document_id for chunk in chunk_list):
            raise ValueError("All replacement chunks must match document_id.")
        if not chunk_list:
            self.remove_document(document_id)
            return []

        retained_ids = [
            chunk_id
            for chunk_id in self.store.chunk_ids
            if self._chunks[chunk_id].document_id != document_id
        ]
        if set(embeddings.chunk_ids).intersection(retained_ids):
            raise ValueError("Replacement chunk IDs collide with indexed chunks.")

        existing_vectors = self.store.vectors()
        vectors_by_id = {
            chunk_id: existing_vectors[position]
            for position, chunk_id in enumerate(self.store.chunk_ids)
            if chunk_id in retained_ids
        }
        ordered_ids = retained_ids + list(embeddings.chunk_ids)
        dimension = self.store.dimension or embeddings.dimension or None
        candidate = VectorStore(dimension=dimension)
        if ordered_ids:
            rows = [vectors_by_id[chunk_id] for chunk_id in retained_ids]
            rows.extend(embeddings.vectors)
            candidate.add(
                EmbeddingBatch(
                    chunk_ids=tuple(ordered_ids),
                    vectors=np.asarray(rows, dtype=np.float32),
                )
            )

        candidate_chunks = {
            chunk_id: chunk
            for chunk_id, chunk in self._chunks.items()
            if chunk.document_id != document_id
        }
        candidate_chunks.update({chunk.chunk_id: chunk for chunk in chunk_list})
        self._commit(candidate, candidate_chunks)
        return list(range(len(retained_ids), len(retained_ids) + len(chunk_list)))

    def remove_document(self, document_id: str) -> int:
        """Remove a document and compact remaining vectors in current order."""
        removed_ids = {
            chunk_id
            for chunk_id, chunk in self._chunks.items()
            if chunk.document_id == document_id
        }
        if not removed_ids:
            return 0

        kept_ids = [
            chunk_id for chunk_id in self.store.chunk_ids if chunk_id not in removed_ids
        ]
        old_vectors = self.store.vectors()
        kept_rows = [
            old_vectors[position]
            for position, chunk_id in enumerate(self.store.chunk_ids)
            if chunk_id in kept_ids
        ]
        candidate = VectorStore(dimension=self.store.dimension)
        if kept_ids:
            candidate.add(
                EmbeddingBatch(
                    chunk_ids=tuple(kept_ids),
                    vectors=np.asarray(kept_rows, dtype=np.float32),
                )
            )
        candidate_chunks = {
            chunk_id: chunk
            for chunk_id, chunk in self._chunks.items()
            if chunk_id not in removed_ids
        }
        self._commit(candidate, candidate_chunks)
        return len(removed_ids)

    def save(self) -> None:
        """Persist the current index and metadata as one committed generation."""
        self._persist_state(self.store, self._chunks)

    def _persist_state(
        self, store: VectorStore, chunks: dict[str, TextChunk]
    ) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        generation = uuid4().hex
        generation_tmp = self.directory / f".tmp-{generation}"
        generation_dir = self.directory / "generations" / generation
        try:
            generation_tmp.mkdir(parents=True)
            if store.dimension is not None:
                faiss = VectorStore._faiss()
                faiss.write_index(store._index, str(generation_tmp / "index.faiss"))

            metadata = {
                "format_version": _FORMAT_VERSION,
                "dimension": store.dimension or 0,
                "vector_count": store.count,
                "chunk_ids": list(store.chunk_ids),
                "chunks": [
                    chunks[chunk_id].model_dump(mode="json")
                    for chunk_id in store.chunk_ids
                ],
            }
            metadata_path = generation_tmp / "metadata.json"
            with metadata_path.open("w", encoding="utf-8") as metadata_file:
                json.dump(metadata, metadata_file, ensure_ascii=False, indent=2)
                metadata_file.flush()
                os.fsync(metadata_file.fileno())

            generation_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(generation_tmp, generation_dir)

            manifest_fd, manifest_temp_name = tempfile.mkstemp(
                prefix=".CURRENT-", suffix=".tmp", dir=self.directory
            )
            try:
                with os.fdopen(manifest_fd, "w", encoding="utf-8") as manifest_file:
                    json.dump(
                        {"format_version": _FORMAT_VERSION, "generation": generation},
                        manifest_file,
                    )
                    manifest_file.flush()
                    os.fsync(manifest_file.fileno())
                os.replace(manifest_temp_name, self.manifest_path)
            finally:
                if os.path.exists(manifest_temp_name):
                    os.unlink(manifest_temp_name)
        except Exception as exc:
            if generation_tmp.exists():
                shutil.rmtree(generation_tmp, ignore_errors=True)
            if isinstance(exc, IndexPersistenceError):
                raise
            raise IndexPersistenceError(f"Unable to save index generation: {exc}") from exc

    def load(self) -> "IndexManager":
        """Load the committed generation; an absent store is an empty index."""
        if not self.manifest_path.exists():
            if self.directory.exists() and any(
                (self.directory / name).exists()
                for name in ("index.faiss", "metadata.json")
            ):
                raise IndexPersistenceError(
                    "Index files exist without CURRENT.json; refusing to load "
                    "an unsynchronized index."
                )
            generations_dir = self.directory / "generations"
            if generations_dir.is_dir() and any(generations_dir.iterdir()):
                raise IndexPersistenceError(
                    "Index generations exist without CURRENT.json; refusing to "
                    "guess which index and metadata belong together."
                )
            return self

        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format_version") != _FORMAT_VERSION:
                raise IndexPersistenceError(
                    "Unsupported index manifest format version."
                )
            generation = manifest.get("generation")
            if not isinstance(generation, str) or not generation.isalnum():
                raise IndexPersistenceError("Invalid index generation in manifest.")
            generation_dir = (self.directory / "generations" / generation).resolve()
            if not generation_dir.is_relative_to(self.directory):
                raise IndexPersistenceError("Index generation path is invalid.")

            metadata = json.loads(
                (generation_dir / "metadata.json").read_text(encoding="utf-8")
            )
            if metadata.get("format_version") != _FORMAT_VERSION:
                raise IndexPersistenceError(
                    "Unsupported index metadata format version."
                )
            chunk_ids = metadata["chunk_ids"]
            chunk_records = metadata["chunks"]
            vector_count = metadata["vector_count"]
            dimension = metadata["dimension"]
            if (
                not isinstance(chunk_ids, list)
                or not isinstance(chunk_records, list)
                or len(chunk_ids) != len(chunk_records)
                or vector_count != len(chunk_ids)
            ):
                raise IndexPersistenceError(
                    "Persisted chunk metadata is not aligned with vector positions."
                )
            if len(set(chunk_ids)) != len(chunk_ids):
                raise IndexPersistenceError("Persisted metadata has duplicate IDs.")

            chunks = [TextChunk.model_validate(item) for item in chunk_records]
            if [chunk.chunk_id for chunk in chunks] != chunk_ids:
                raise IndexPersistenceError(
                    "Persisted chunk IDs do not match metadata records."
                )
            if vector_count == 0:
                if (generation_dir / "index.faiss").exists():
                    faiss = VectorStore._faiss()
                    index = faiss.read_index(str(generation_dir / "index.faiss"))
                    if int(index.ntotal) != 0 or int(index.d) != int(dimension):
                        raise IndexPersistenceError(
                            "Empty FAISS index dimension/count mismatch."
                        )
                    store = VectorStore(dimension=int(dimension))
                    store._index = index
                else:
                    if int(dimension) != 0:
                        raise IndexPersistenceError(
                            "Dimensioned empty index is missing its FAISS file."
                        )
                    store = VectorStore()
            else:
                if int(dimension) < 1:
                    raise IndexPersistenceError("Persisted index dimension is invalid.")
                faiss = VectorStore._faiss()
                index = faiss.read_index(str(generation_dir / "index.faiss"))
                if (
                    int(index.ntotal) != vector_count
                    or int(index.d) != int(dimension)
                    or index.metric_type != faiss.METRIC_INNER_PRODUCT
                ):
                    raise IndexPersistenceError(
                        "FAISS index count, metric, or dimension is incompatible "
                        "with persisted metadata."
                    )
                store = VectorStore.from_index(index, chunk_ids)

            self.store = store
            self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
            return self
        except IndexPersistenceError:
            raise
        except Exception as exc:
            raise IndexPersistenceError(
                f"Unable to load index from '{self.directory}': {exc}"
            ) from exc
