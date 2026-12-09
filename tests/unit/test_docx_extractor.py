
import pytest
from docx import Document

from src.ingestion.docx_extractor import (
    DOCXExtractor,
    DOCXExtractionError,
)
from src.core.schemas import FileType, SourceType


@pytest.fixture
def sample_docx(tmp_path):
    path = tmp_path / "sample.docx"

    document = Document()
    document.add_paragraph("AuthenIQ is a content integrity system.")
    document.add_paragraph("It detects similarities between documents.")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Name"
    table.cell(0, 1).text = "Score"
    table.cell(1, 0).text = "Document A"
    table.cell(1, 1).text = "95"

    document.save(path)
    return path


def test_extract_docx_success(sample_docx):
    result = DOCXExtractor().extract(sample_docx)

    assert result.extraction_success is True
    assert result.file_type == FileType.DOCX
    assert "AuthenIQ" in result.extracted_text


def test_paragraphs_are_extracted(sample_docx):
    result = DOCXExtractor().extract(sample_docx)

    paragraph_segments = [
        segment for segment in result.segments
        if segment.metadata["content_type"] == "paragraph"
    ]

    assert len(paragraph_segments) == 2
    assert paragraph_segments[0].location.source_type == (
        SourceType.DOCUMENT_PARAGRAPH
    )


def test_table_cells_are_extracted(sample_docx):
    result = DOCXExtractor().extract(sample_docx)

    table_segments = [
        segment for segment in result.segments
        if segment.metadata["content_type"] == "table_cell"
    ]

    assert len(table_segments) == 4
    assert "Document A" in result.extracted_text


def test_metadata_counts(sample_docx):
    result = DOCXExtractor().extract(sample_docx)

    assert result.metadata["paragraph_count"] == 2
    assert result.metadata["table_cell_count"] == 4
    assert result.metadata["table_count"] == 1


def test_missing_file_raises_error(tmp_path):
    with pytest.raises(DOCXExtractionError, match="File not found"):
        DOCXExtractor().extract(tmp_path / "missing.docx")


def test_unsupported_file_type(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_text("Not a DOCX")

    with pytest.raises(DOCXExtractionError, match="Unsupported"):
        DOCXExtractor().extract(path)


def test_empty_docx_raises_error(tmp_path):
    path = tmp_path / "empty.docx"
    Document().save(path)

    with pytest.raises(DOCXExtractionError, match="No extractable text"):
        DOCXExtractor().extract(path)


def test_corrupted_docx_raises_error(tmp_path):
    path = tmp_path / "corrupted.docx"
    path.write_text("This is not a valid DOCX file.")

    with pytest.raises(DOCXExtractionError, match="Unable to open"):
        DOCXExtractor().extract(path)
