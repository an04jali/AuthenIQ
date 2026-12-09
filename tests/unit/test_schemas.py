
import pytest
from pydantic import ValidationError

from src.core.schemas import (
    FileType,
    SourceLocation,
    SourceType,
    ExtractedDocument,
    TextChunk,
    IntegrityScores,
)


def test_pdf_document_creation():
    document = ExtractedDocument(
        file_name="sample.pdf",
        file_type=FileType.PDF,
        file_path="data/sample_submissions/sample.pdf",
        extracted_text="This is a sample submission.",
    )

    assert document.file_type == FileType.PDF
    assert document.extraction_success is True


def test_page_location():
    location = SourceLocation(
        source_type=SourceType.DOCUMENT_PAGE,
        page_number=2,
    )

    assert location.page_number == 2


def test_video_timestamp():
    location = SourceLocation(
        source_type=SourceType.VIDEO_TIMESTAMP,
        start_seconds=10.5,
        end_seconds=20.0,
    )

    assert location.end_seconds > location.start_seconds


def test_invalid_similarity_percentage():
    with pytest.raises(ValidationError):
        IntegrityScores(
            peer_similarity_percentage=120,
            external_similarity_percentage=20,
            ai_generated_probability=50,
        )


def test_text_chunk_creation():
    chunk = TextChunk(
        document_id="doc-001",
        file_name="sample.pdf",
        file_type=FileType.PDF,
        text="This is a meaningful text chunk.",
        chunk_index=0,
    )

    assert chunk.chunk_index == 0
    assert len(chunk.text) > 0


def test_failed_extraction_requires_error():
    with pytest.raises(ValidationError):
        ExtractedDocument(
            file_name="broken.pdf",
            file_type=FileType.PDF,
            file_path="broken.pdf",
            extraction_success=False,
        )
