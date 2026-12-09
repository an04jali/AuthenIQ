import numpy as np
import pytest

from src.core.schemas import FileType, SourceLocation, SourceType, TextChunk
from src.detection.cross_modal_match import CrossModalMatchDetector
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.index_manager import IndexManager
from src.indexing.retriever import Retriever


def chunk(chunk_id, document_id, file_type, text, *, page=None, start=None, end=None):
    if file_type == FileType.MP4:
        location = SourceLocation(
            source_type=SourceType.VIDEO_TIMESTAMP,
            start_seconds=start,
            end_seconds=end,
        )
    else:
        location = SourceLocation(
            source_type=SourceType.DOCUMENT_PAGE,
            page_number=page or 1,
        )
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=f"{document_id}.{file_type.value}",
        file_type=file_type,
        text=text,
        chunk_index=0,
        location=location,
    )


def batch(chunks, vectors):
    return EmbeddingBatch(
        chunk_ids=tuple(item.chunk_id for item in chunks),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def test_pdf_to_video_match_preserves_page_and_timestamp(tmp_path):
    written = chunk(
        "paper", "submission", FileType.PDF,
        "Written content describing a specific environmental study.", page=7,
    )
    transcript = chunk(
        "speech", "presentation", FileType.MP4,
        "Transcript describes that environmental study in spoken form.",
        start=12.5, end=18.25,
    )
    manager = IndexManager(tmp_path / "index")
    manager.add([transcript], batch([transcript], [[0.95, np.sqrt(1 - 0.95**2)]]))
    detector = CrossModalMatchDetector(Retriever(manager), threshold=0.9, top_k=5)

    matches = detector.find_matches([written], batch([written], [[1, 0]]))

    assert len(matches) == 1
    match = matches[0]
    assert match.match_type == "cross_modal"
    assert match.query_document_id == "submission"
    assert match.matched_document_id == "presentation"
    assert match.query_location.page_number == 7
    assert match.matched_location.start_seconds == 12.5
    assert match.matched_location.end_seconds == 18.25
    assert match.query_passage == written.text
    assert match.matched_passage == transcript.text
    assert "recognition errors" in match.explanation


def test_video_query_matches_written_index_without_duplicate_pairs(tmp_path):
    written = chunk("paper", "submission", FileType.DOCX, "Written paragraph", page=2)
    transcript = chunk(
        "speech", "presentation", FileType.MP4, "Spoken paragraph",
        start=3.0, end=5.0,
    )
    manager = IndexManager(tmp_path / "index")
    manager.add([written], batch([written], [[1, 0]]))
    detector = CrossModalMatchDetector(Retriever(manager), threshold=0.8)

    matches = detector.find_matches([transcript], batch([transcript], [[0.9, 0.4358899]]))

    assert len(matches) == 1
    assert matches[0].query_chunk_id == "paper"
    assert matches[0].matched_chunk_id == "speech"
    assert matches[0].query_location.page_number == 2
    assert matches[0].matched_location.start_seconds == 3.0


def test_same_document_is_excluded_and_threshold_applies(tmp_path):
    same_doc_text = chunk("same-text", "same", FileType.PDF, "same document text")
    same_doc_video = chunk(
        "same-video", "same", FileType.MP4, "same document speech", start=0, end=1
    )
    low_video = chunk(
        "low-video", "other", FileType.MP4, "unrelated speech", start=1, end=2
    )
    manager = IndexManager(tmp_path / "index")
    indexed = [same_doc_video, low_video]
    manager.add(indexed, batch(indexed, [[1, 0], [0.7, np.sqrt(1 - 0.7**2)]]))
    detector = CrossModalMatchDetector(Retriever(manager), threshold=0.8)

    matches = detector.find_matches([same_doc_text], batch([same_doc_text], [[1, 0]]))

    assert matches == []


def test_empty_and_invalid_inputs(tmp_path):
    detector = CrossModalMatchDetector(Retriever(IndexManager(tmp_path / "empty")))
    empty = EmbeddingBatch(chunk_ids=(), vectors=np.empty((0, 0), dtype=np.float32))
    assert detector.find_matches([], empty) == []
    query = chunk("q", "doc", FileType.PDF, "text")
    with pytest.raises(ValueError, match="order must match"):
        detector.find_matches([query], batch([chunk("other", "doc", FileType.PDF, "x")], [[1, 0]]))
    with pytest.raises(ValueError, match="threshold"):
        CrossModalMatchDetector(detector.retriever, threshold=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        CrossModalMatchDetector(detector.retriever, top_k=0)
