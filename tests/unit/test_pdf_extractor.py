
import pymupdf
import pytest
import pymupdf

from src.ingestion.pdf_extractor import (
    PDFExtractor,
    PDFExtractionError,
)
from src.core.schemas import FileType, SourceType


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a temporary two-page PDF."""

    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as document:
        page1 = document.new_page()
        page1.insert_text(
            (72, 72),
            "AuthenIQ detects content similarity."
        )

        page2 = document.new_page()
        page2.insert_text(
            (72, 72),
            "This is the second page of the submission."
        )

        document.save(pdf_path)

    return pdf_path


def test_extract_pdf_success(sample_pdf):
    result = PDFExtractor().extract(sample_pdf)

    assert result.file_type == FileType.PDF
    assert result.extraction_success is True
    assert len(result.segments) == 2
    assert "AuthenIQ" in result.extracted_text


def test_page_metadata_preserved(sample_pdf):
    result = PDFExtractor().extract(sample_pdf)

    assert result.segments[0].location.page_number == 1
    assert result.segments[1].location.page_number == 2


def test_pdf_page_count(sample_pdf):
    result = PDFExtractor().extract(sample_pdf)

    assert result.metadata["page_count"] == 2
    assert result.metadata["extracted_page_count"] == 2


def test_missing_pdf_raises_error(tmp_path):
    missing = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        PDFExtractor().extract(missing)


def test_unsupported_file_type(tmp_path):
    text_file = tmp_path / "sample.txt"
    text_file.write_text("Not a PDF")

    with pytest.raises(PDFExtractionError):
        PDFExtractor().extract(text_file)


def test_empty_pdf_raises_error(tmp_path):
    empty_pdf = tmp_path / "empty.pdf"

    with pymupdf.open() as document:
        document.new_page()
        document.save(empty_pdf)

    with pytest.raises(PDFExtractionError):
        PDFExtractor().extract(empty_pdf)
