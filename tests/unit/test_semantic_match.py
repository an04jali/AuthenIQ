import numpy as np
import pytest

from src.core.schemas import FileType, SourceLocation, SourceType, TextChunk
from src.detection.semantic_match import SemanticMatchDetector
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.index_manager import IndexManager
from src.indexing.retriever import Retriever


def chunk(chunk_id, document_id, text, index=0):
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=f"{document_id}.pdf",
        file_type=FileType.PDF,
        text=text,
        chunk_index=index,
        location=SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=index + 1),
    )


def batch(chunks, vectors):
    return EmbeddingBatch(
        chunk_ids=tuple(item.chunk_id for item in chunks),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def detector_for(tmp_path, chunks, vectors, threshold=0.8):
    manager = IndexManager(tmp_path / "index")
    manager.add(chunks, batch(chunks, vectors))
    return SemanticMatchDetector(Retriever(manager), threshold=threshold, top_k=5)


def test_semantic_paraphrase_returns_explainable_chunk_evidence(tmp_path):
    query = chunk("query", "new-doc", "A passage describing a fast fox.")
    indexed = [
        chunk("same-doc", "new-doc", "The quick fox jumps."),
        chunk("paraphrase", "peer-doc", "A rapid fox leaps over the dog."),
    ]
    detector = detector_for(
        tmp_path,
        indexed,
        [[1, 0], [0.9, 0.4358899]],
        threshold=0.85,
    )

    matches = detector.find_matches([query], batch([query], [[1, 0]]))

    assert len(matches) == 1
    match = matches[0]
    assert match.query_chunk_id == "query"
    assert match.matched_chunk_id == "paraphrase"
    assert match.query_document_id == "new-doc"
    assert match.matched_document_id == "peer-doc"
    assert match.similarity_score == pytest.approx(0.9, abs=1e-6)
    assert match.query_passage == query.text
    assert match.matched_passage == indexed[1].text
    assert match.query_location.page_number == 1
    assert "threshold" in match.explanation


def test_threshold_excludes_below_cutoff_and_accepts_equal_score(tmp_path):
    query = chunk("q", "query-doc", "query passage")
    candidates = [
        chunk("low", "low-doc", "low passage"),
        chunk("at-cutoff", "match-doc", "at cutoff passage"),
    ]
    detector = detector_for(
        tmp_path,
        candidates,
        [[0.79, np.sqrt(1 - 0.79**2)], [0.8, 0.6]],
        threshold=0.8,
    )

    matches = detector.find_matches([query], batch([query], [[1, 0]]))

    assert [match.matched_chunk_id for match in matches] == ["at-cutoff"]


def test_same_document_and_self_matches_are_excluded(tmp_path):
    query = chunk("query", "doc-a", "query content")
    indexed = [
        chunk("self", "doc-a", "self content"),
        chunk("peer", "doc-b", "peer content"),
    ]
    detector = detector_for(tmp_path, indexed, [[1, 0], [0, 1]], threshold=0.0)

    matches = detector.find_matches([query], batch([query], [[1, 0]]))

    assert all(match.matched_document_id != "doc-a" for match in matches)
    assert all(match.matched_chunk_id != "query" for match in matches)


def test_reciprocal_query_batch_deduplicates_evidence(tmp_path):
    chunks = [
        chunk("a", "doc-a", "same topic from angle a"),
        chunk("b", "doc-b", "same topic from angle b"),
    ]
    detector = detector_for(tmp_path, chunks, [[1, 0], [0.99, 0.1]], threshold=0.9)

    matches = detector.find_matches(chunks, batch(chunks, [[1, 0], [0.99, 0.1]]))

    assert len(matches) == 1
    assert {matches[0].query_chunk_id, matches[0].matched_chunk_id} == {"a", "b"}


def test_empty_and_invalid_inputs(tmp_path):
    detector = SemanticMatchDetector(Retriever(IndexManager(tmp_path / "empty")))
    empty = EmbeddingBatch(chunk_ids=(), vectors=np.empty((0, 0), dtype=np.float32))
    assert detector.find_matches([], empty) == []

    query = chunk("q", "doc", "passage")
    with pytest.raises(TypeError, match="sequence of TextChunk"):
        detector.find_matches("bad", empty)
    with pytest.raises(ValueError, match="order must match"):
        detector.find_matches([query], batch([chunk("other", "doc", "x")], [[1, 0]]))
    with pytest.raises(ValueError, match="threshold"):
        detector.find_matches([query], batch([query], [[1, 0]]), threshold=float("nan"))
    with pytest.raises(ValueError, match="threshold"):
        SemanticMatchDetector(detector.retriever, threshold=1.1)
    with pytest.raises(ValueError, match="top_k"):
        SemanticMatchDetector(detector.retriever, top_k=0)
