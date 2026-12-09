import json

import numpy as np
import pytest

from src.core.schemas import FileType, SourceLocation, SourceType, TextChunk
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.index_manager import IndexManager, IndexPersistenceError
from src.indexing.vector_store import VectorStoreError


def make_chunk(chunk_id, document_id, index=0, file_type=FileType.PDF):
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=f"{document_id}.{file_type.value}",
        file_type=file_type,
        text=f"Text for {chunk_id}",
        chunk_index=index,
        location=SourceLocation(
            source_type=SourceType.DOCUMENT_PAGE,
            page_number=index + 1,
        ),
    )


def embeddings(chunks, vectors):
    return EmbeddingBatch(
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def add_doc(manager, document_id, vectors, file_type=FileType.PDF):
    chunks = [
        make_chunk(f"{document_id}-{index}", document_id, index, file_type)
        for index in range(len(vectors))
    ]
    manager.add_document(chunks, embeddings(chunks, vectors))
    return chunks


def test_persistence_reload_preserves_vectors_order_and_source_metadata(tmp_path):
    manager = IndexManager(tmp_path / "index")
    chunks = add_doc(manager, "doc-a", [[1, 0], [0, 1]])
    manager.save()

    loaded = IndexManager(manager.directory).load()

    assert loaded.chunk_ids == ("doc-a-0", "doc-a-1")
    assert loaded.dimension == 2
    assert loaded.count == 2
    assert loaded.get_chunk("doc-a-0").document_id == "doc-a"
    assert loaded.get_chunk("doc-a-0").file_name == "doc-a.pdf"
    assert loaded.get_chunk("doc-a-0").file_type == FileType.PDF
    assert loaded.get_chunk("doc-a-0").text == chunks[0].text
    assert loaded.get_chunk("doc-a-0").location.page_number == 1
    assert loaded.get_chunk("doc-a-1").chunk_index == 1
    np.testing.assert_allclose(loaded.store.vectors(), [[1, 0], [0, 1]])


def test_adding_new_document_appends_without_losing_prior_metadata(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "first", [[1, 0]])
    original_store = manager.store
    add_doc(manager, "second", [[0, 1]])

    loaded = IndexManager(manager.directory).load()
    assert loaded.chunk_ids == ("first-0", "second-0")
    assert loaded.count == 2
    assert loaded.get_chunk("first-0") is not None
    assert loaded.get_chunk("second-0") is not None
    assert manager.store is original_store


def test_failed_atomic_commit_rolls_back_in_memory_append(tmp_path, monkeypatch):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "first", [[1, 0]])
    original_ids = manager.chunk_ids

    def fail_save(*args, **kwargs):
        raise IndexPersistenceError("simulated disk failure")

    monkeypatch.setattr(manager, "_persist_state", fail_save)
    next_chunk = make_chunk("second-0", "second")
    with pytest.raises(IndexPersistenceError, match="simulated disk failure"):
        manager.add([next_chunk], embeddings([next_chunk], [[0, 1]]))

    assert manager.chunk_ids == original_ids
    assert manager.get_chunk("second-0") is None
    assert IndexManager(manager.directory).load().chunk_ids == original_ids


def test_duplicate_chunk_ids_and_misalignment_do_not_mutate_index(tmp_path):
    manager = IndexManager(tmp_path / "index")
    existing = add_doc(manager, "doc", [[1, 0]])
    conflicting = make_chunk("doc-0", "other")

    with pytest.raises(VectorStoreError, match="already exists"):
        manager.add([conflicting], embeddings([conflicting], [[0, 1]]))
    assert manager.count == 1
    assert manager.get_chunk(existing[0].chunk_id).document_id == "doc"

    out_of_order = [make_chunk("x", "other"), make_chunk("y", "other", 1)]
    mismatched_batch = EmbeddingBatch(
        chunk_ids=("y", "x"), vectors=np.asarray([[1, 0], [0, 1]], dtype=np.float32)
    )
    with pytest.raises(ValueError, match="order must match"):
        manager.add(out_of_order, mismatched_batch)
    assert manager.count == 1


def test_removing_document_compacts_vectors_and_persists(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "keep", [[1, 0]])
    add_doc(manager, "remove", [[0, 1], [-1, 0]])

    assert manager.remove_document("remove") == 2
    assert manager.remove_document("missing") == 0
    assert manager.chunk_ids == ("keep-0",)

    loaded = IndexManager(manager.directory).load()
    assert loaded.chunk_ids == ("keep-0",)
    assert loaded.get_chunk("remove-0") is None
    np.testing.assert_allclose(loaded.store.vectors(), [[1, 0]])


def test_updating_document_replaces_old_chunks_and_preserves_other_docs(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "one", [[1, 0]])
    add_doc(manager, "two", [[0, 1]])
    replacements = [make_chunk("one-new", "one", index=2, file_type=FileType.DOCX)]

    positions = manager.update_document(
        "one", replacements, embeddings(replacements, [[-1, 0]])
    )

    assert positions == [1]
    loaded = IndexManager(manager.directory).load()
    assert loaded.chunk_ids == ("two-0", "one-new")
    assert loaded.get_chunk("one-0") is None
    assert loaded.get_chunk("one-new").file_type == FileType.DOCX
    assert loaded.count == 2


def test_update_with_empty_chunks_removes_document(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "one", [[1, 0]])
    empty = EmbeddingBatch(chunk_ids=(), vectors=np.empty((0, 0), dtype=np.float32))

    manager.update_document("one", [], empty)

    assert manager.count == 0
    assert IndexManager(manager.directory).load().count == 0


def test_metadata_and_index_must_remain_aligned(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "doc", [[1, 0]])
    generation = json.loads(manager.manifest_path.read_text())["generation"]
    metadata_path = manager.directory / "generations" / generation / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["vector_count"] = 2
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(IndexPersistenceError, match="not aligned"):
        IndexManager(manager.directory).load()


def test_missing_store_loads_as_empty_and_incomplete_store_errors(tmp_path):
    assert IndexManager(tmp_path / "absent").load().count == 0
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "index.faiss").write_bytes(b"orphan")

    with pytest.raises(IndexPersistenceError, match="without CURRENT"):
        IndexManager(incomplete).load()

    orphaned = tmp_path / "orphaned"
    (orphaned / "generations" / "old-generation").mkdir(parents=True)
    with pytest.raises(IndexPersistenceError, match="without CURRENT"):
        IndexManager(orphaned).load()


def test_corrupted_faiss_file_is_reported(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "doc", [[1, 0]])
    generation = json.loads(manager.manifest_path.read_text())["generation"]
    index_path = manager.directory / "generations" / generation / "index.faiss"
    index_path.write_bytes(b"not a FAISS index")

    with pytest.raises(IndexPersistenceError, match="Unable to load index"):
        IndexManager(manager.directory).load()


def test_incompatible_metadata_dimension_is_reported(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "doc", [[1, 0]])
    generation = json.loads(manager.manifest_path.read_text())["generation"]
    metadata_path = manager.directory / "generations" / generation / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["dimension"] = 3
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(IndexPersistenceError, match="dimension"):
        IndexManager(manager.directory).load()


def test_add_rejects_dimension_change_without_mutation(tmp_path):
    manager = IndexManager(tmp_path / "index")
    add_doc(manager, "doc-a", [[1, 0]])
    next_chunk = make_chunk("doc-b-0", "doc-b")

    with pytest.raises(VectorStoreError, match="dimension mismatch"):
        manager.add([next_chunk], embeddings([next_chunk], [[1, 0, 0]]))

    assert manager.chunk_ids == ("doc-a-0",)
