
import pytest

from src.core.schemas import (
    ExtractedDocument,
    ExtractedSegment,
    FileType,
    SourceLocation,
    SourceType,
)
from src.preprocessing.chunker import TextChunker


@pytest.fixture
def chunker():
    return TextChunker(
        max_words=10,
        overlap_words=2,
        min_words=1,
    )


def make_document(text):
    location = SourceLocation(
        source_type=SourceType.DOCUMENT_PAGE,
        page_number=1,
    )

    segment = ExtractedSegment(
        text=text,
        location=location,
    )

    return ExtractedDocument(
        document_id="doc_001",
        file_name="sample.pdf",
        file_type=FileType.PDF,
        file_path="sample.pdf",
        extracted_text=text,
        segments=[segment],
        locations=[location],
        metadata={},
        extraction_success=True,
    )


def test_short_text_creates_one_chunk(chunker):
    text = "This is a short sample document."
    chunks = chunker.chunk_text(text)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_empty_text_returns_no_chunks(chunker):
    assert chunker.chunk_text("") == []
    assert chunker.chunk_text("   ") == []


def test_long_text_is_split(chunker):
    text = " ".join(f"word{i}" for i in range(25))
    chunks = chunker.chunk_text(text)

    assert len(chunks) > 1
    assert all(len(chunk.split()) <= 10 for chunk in chunks)


def test_chunks_have_expected_overlap(chunker):
    text = " ".join(f"word{i}" for i in range(18))
    chunks = chunker.chunk_text(text)

    first_words = chunks[0].split()
    second_words = chunks[1].split()

    assert first_words[-2:] == second_words[:2]


def test_all_words_are_preserved(chunker):
    text = " ".join(f"word{i}" for i in range(25))
    chunks = chunker.chunk_text(text)

    reconstructed = {
        word for chunk in chunks for word in chunk.split()
    }

    assert reconstructed == set(text.split())


def test_chunk_document_preserves_metadata(chunker):
    document = make_document("This is a sample document for testing.")
    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].document_id == "doc_001"
    assert chunks[0].file_name == "sample.pdf"
    assert chunks[0].file_type == FileType.PDF
    assert chunks[0].location.page_number == 1


def test_chunk_document_creates_sequential_indices(chunker):
    text = " ".join(f"word{i}" for i in range(25))
    document = make_document(text)
    chunks = chunker.chunk_document(document)

    assert [chunk.chunk_index for chunk in chunks] == list(
        range(len(chunks))
    )


def test_chunk_document_sets_token_count(chunker):
    document = make_document("One two three four five.")
    chunks = chunker.chunk_document(document)

    assert chunks[0].token_count == 5


def test_failed_document_returns_no_chunks(chunker):
    document = make_document("Some text")
    document.extraction_success = False

    assert chunker.chunk_document(document) == []


def test_multiple_documents_are_chunked(chunker):
    documents = [
        make_document("First document content."),
        make_document("Second document content."),
    ]

    chunks = chunker.chunk_documents(documents)

    assert len(chunks) == 2
    assert chunks[0].document_id == "doc_001"


def test_invalid_chunker_configuration():
    with pytest.raises(ValueError):
        TextChunker(max_words=10, overlap_words=10)

    with pytest.raises(ValueError):
        TextChunker(max_words=0)


def test_non_string_text_raises_error(chunker):
    with pytest.raises(TypeError):
        chunker.chunk_text(123)


def test_invalid_document_type_raises_error(chunker):
    with pytest.raises(TypeError):
        chunker.chunk_document("not a document")
