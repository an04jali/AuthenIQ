import numpy as np
import pytest

from src.embeddings.embedder import EmbeddingBatch
from src.indexing.vector_store import VectorStore, VectorStoreError


def batch(ids, vectors):
    return EmbeddingBatch(
        chunk_ids=tuple(ids),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def test_insert_and_stable_vector_position_mapping():
    store = VectorStore()
    positions = store.add(batch(["a", "b"], [[1, 0], [0, 2]]))

    assert positions == [0, 1]
    assert store.chunk_ids == ("a", "b")
    assert store.count == 2
    np.testing.assert_allclose(store.vectors(), [[1, 0], [0, 1]])


def test_cosine_similarity_and_top_k_ordering():
    store = VectorStore()
    store.add(batch(
        ["x", "near", "opposite"],
        [[1, 0], [1, 1], [-1, 0]],
    ))

    results = store.search([1, 0], top_k=3)

    assert [item.chunk_id for item in results] == ["x", "near", "opposite"]
    assert [item.score for item in results] == pytest.approx([1.0, 2 ** -0.5, -1.0])
    assert all(-1.0 <= item.score <= 1.0 for item in results)


def test_search_excludes_query_chunk_and_returns_requested_count():
    store = VectorStore()
    store.add(batch(["self", "one", "two"], [[1, 0], [0.9, 0.1], [0, 1]]))

    results = store.search([1, 0], top_k=2, exclude_chunk_id="self")

    assert [item.chunk_id for item in results] == ["one", "two"]


def test_duplicate_ids_within_or_across_batches_are_rejected():
    store = VectorStore()
    with pytest.raises(VectorStoreError, match="duplicate chunk IDs"):
        store.add(batch(["a", "a"], [[1, 0], [0, 1]]))

    store.add(batch(["a"], [[1, 0]]))
    with pytest.raises(VectorStoreError, match="already exists"):
        store.add(batch(["a"], [[0, 1]]))


def test_dimension_mismatch_is_rejected():
    store = VectorStore()
    store.add(batch(["a"], [[1, 0]]))

    with pytest.raises(VectorStoreError, match="dimension mismatch"):
        store.add(batch(["b"], [[1, 0, 0]]))

    with pytest.raises(ValueError, match="Query dimension mismatch"):
        store.search([1, 0, 0])


def test_empty_index_and_empty_batches():
    store = VectorStore()

    assert store.add(batch([], np.empty((0, 0), dtype=np.float32))) == []
    assert store.search([1.0, 0.0]) == []
    assert store.count == 0


@pytest.mark.parametrize(
    "vectors, message",
    [
        ([[float("nan"), 0]], "non-finite"),
        ([[float("inf"), 0]], "non-finite"),
        ([[0, 0]], "zero length"),
    ],
)
def test_invalid_vectors_are_rejected(vectors, message):
    with pytest.raises(VectorStoreError, match=message):
        VectorStore().add(batch(["a"], vectors))


@pytest.mark.parametrize("query", [[], [[1, 0]], [0, 0], [float("nan"), 1]])
def test_invalid_queries_are_rejected(query):
    with pytest.raises(ValueError):
        VectorStore().search(query)


def test_top_k_must_be_positive():
    with pytest.raises(ValueError, match="top_k"):
        VectorStore().search([1, 0], top_k=0)
