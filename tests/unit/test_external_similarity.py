import numpy as np
import pytest

from src.core.schemas import FileType, SourceLocation, SourceType, TextChunk
from src.detection.external_similarity import (
    ExternalSimilarityDetector,
    ReferenceSourceMetadata,
)
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.index_manager import IndexManager
from src.indexing.retriever import Retriever


def chunk(chunk_id, document_id, text, file_name=None, page=1):
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=file_name or f"{document_id}.pdf",
        file_type=FileType.PDF,
        text=text,
        chunk_index=page - 1,
        location=SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=page),
    )


def batch(chunks, vectors):
    return EmbeddingBatch(
        chunk_ids=tuple(item.chunk_id for item in chunks),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def detector(manager, reference_ids, metadata=None, threshold=0.8):
    return ExternalSimilarityDetector(
        Retriever(manager),
        reference_document_ids=reference_ids,
        reference_sources=metadata,
        semantic_threshold=threshold,
        top_k=5,
    )


def test_external_exact_match_preserves_source_name_and_metadata(tmp_path):
    passage = "This exact reference passage is long enough to be meaningful."
    submission = chunk("sub-chunk", "submission", f"Opening. {passage} Ending.")
    reference = chunk("ref-chunk", "reference-1", passage, "reference.pdf", page=4)
    manager = IndexManager(tmp_path / "index")
    manager.add([reference], batch([reference], [[1, 0]]))
    source = ReferenceSourceMetadata(
        source_name="Open Research Archive",
        source_uri="https://example.invalid/item/1",
        publisher="Example Institute",
        license="CC-BY-4.0",
        metadata={"collection": "climate"},
    )
    matcher = detector(manager, {"reference-1"}, {"reference-1": source})

    matches = matcher.find_matches([submission], batch([submission], [[1, 0]]))

    assert len(matches) == 1
    result = matches[0]
    assert result.match_type == "external_exact"
    assert result.score == 1.0
    assert result.source_name == "Open Research Archive"
    assert result.source_metadata.source_uri.endswith("/1")
    assert result.source_metadata.metadata["collection"] == "climate"
    assert result.evidence.query_passage == submission.text
    assert result.evidence.matched_passage == passage
    assert result.evidence.matched_location.page_number == 4


def test_semantic_reference_match_and_internal_documents_are_filtered(tmp_path):
    submission = chunk("sub", "submission", "A novel summary of a scientific result.")
    internal = chunk("peer", "internal-peer", "Internal peer document.")
    reference = chunk("ref", "ref-1", "Reference source paraphrases the result.", "paper.pdf")
    manager = IndexManager(tmp_path / "index")
    manager.add(
        [internal, reference],
        batch([internal, reference], [[1, 0], [0.9, 0.4358899]]),
    )
    matcher = detector(
        manager,
        {"ref-1"},
        {"ref-1": {"source_name": "Reference Paper", "publisher": "Lab"}},
    )

    matches = matcher.find_matches([submission], batch([submission], [[1, 0]]))

    assert len(matches) == 1
    assert matches[0].match_type == "external_semantic"
    assert matches[0].score == pytest.approx(0.9, abs=1e-6)
    assert matches[0].source_name == "Reference Paper"
    assert matches[0].source_metadata.publisher == "Lab"
    assert matches[0].evidence.matched_document_id == "ref-1"


def test_internal_exact_and_semantic_matches_are_not_returned(tmp_path):
    text = "This content is copied from an internal peer submission."
    submission = chunk("sub", "submission", text)
    internal = chunk("peer", "internal-peer", text)
    manager = IndexManager(tmp_path / "index")
    manager.add([internal], batch([internal], [[1, 0]]))
    matcher = detector(manager, set(), threshold=0.0)

    assert matcher.find_matches([submission], batch([submission], [[1, 0]])) == []


def test_empty_reference_corpus_returns_no_matches(tmp_path):
    submission = chunk("sub", "submission", "A normal submission passage.")
    manager = IndexManager(tmp_path / "index")
    matcher = detector(manager, {"missing-reference"})

    assert matcher.find_matches([submission], batch([submission], [[1, 0]])) == []


def test_semantic_exact_duplicate_pair_is_reported_once_as_exact(tmp_path):
    text = "A matching passage long enough for exact lookup and scoring."
    submission = chunk("sub", "submission", text)
    reference = chunk("ref", "ref-1", text)
    manager = IndexManager(tmp_path / "index")
    manager.add([reference], batch([reference], [[1, 0]]))
    matcher = detector(manager, {"ref-1"})

    matches = matcher.find_matches([submission], batch([submission], [[1, 0]]))

    assert len(matches) == 1
    assert matches[0].match_type == "external_exact"


def test_invalid_threshold_input_alignment_and_source_metadata(tmp_path):
    manager = IndexManager(tmp_path / "index")
    with pytest.raises(ValueError, match="threshold"):
        detector(manager, set(), threshold=1.5)
    with pytest.raises(ValueError, match="top_k"):
        ExternalSimilarityDetector(Retriever(manager), top_k=0)
    with pytest.raises(ValueError, match="reference_document_ids"):
        ExternalSimilarityDetector(Retriever(manager), reference_document_ids={""})

    submission = chunk("sub", "submission", "A long enough submission passage.")
    matcher = detector(manager, {"ref-1"})
    with pytest.raises(ValueError, match="order must match"):
        matcher.find_matches(
            [submission],
            EmbeddingBatch(chunk_ids=("other",), vectors=np.asarray([[1, 0]], dtype=np.float32)),
        )

    ref = chunk("ref", "ref-1", "This is a long exact reference passage.")
    manager.add([ref], batch([ref], [[1, 0]]))
    invalid_metadata = ExternalSimilarityDetector(
        Retriever(manager),
        {"ref-1"},
        {"ref-1": 4},
        semantic_threshold=0.8,
    )
    with pytest.raises(TypeError, match="must be a mapping"):
        invalid_metadata.find_matches([submission], batch([submission], [[1, 0]]))
