import numpy as np
import pytest

from src.core.schemas import FileType, SourceLocation, SourceType, TextChunk
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.index_manager import IndexManager
from src.indexing.retriever import Retriever


def make_chunk(chunk_id, document_id, file_type=FileType.PDF, page=1):
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=f"{document_id}.{file_type.value}",
        file_type=file_type,
        text=f"passage {chunk_id}",
        chunk_index=page - 1,
        location=SourceLocation(
            source_type=SourceType.DOCUMENT_PAGE,
            page_number=page,
        ),
    )


@pytest.fixture
def populated_index(tmp_path):
    manager = IndexManager(tmp_path / "index")
    chunks = [
        make_chunk("q", "doc-a", FileType.PDF, 1),
        make_chunk("peer-pdf", "doc-b", FileType.PDF, 2),
        make_chunk("peer-docx", "doc-c", FileType.DOCX, 3),
    ]
    batch = EmbeddingBatch(
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
        vectors=np.asarray([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32),
    )
    manager.add(chunks, batch)
    return manager


def test_retriever_returns_source_aware_top_k(populated_index):
    results = Retriever(populated_index).retrieve([1, 0], top_k=2)

    assert [result.chunk_id for result in results] == ["q", "peer-pdf"]
    assert results[1].text == "passage peer-pdf"
    assert results[1].location.page_number == 2
    assert results[1].score == pytest.approx(0.9938837, abs=1e-6)


def test_filters_by_document_and_file_type(populated_index):
    retriever = Retriever(populated_index)

    by_document = retriever.retrieve([1, 0], document_id="doc-c")
    by_type = retriever.retrieve([1, 0], file_type="docx")

    assert [item.document_id for item in by_document] == ["doc-c"]
    assert [item.file_type for item in by_type] == [FileType.DOCX]


def test_excludes_same_document_for_peer_comparison(populated_index):
    results = Retriever(populated_index).retrieve(
        [1, 0],
        top_k=5,
        query_document_id="doc-a",
        exclude_same_document=True,
    )

    assert [item.document_id for item in results] == ["doc-b", "doc-c"]


def test_excludes_self_chunk_and_supports_direct_document_exclusion(populated_index):
    retriever = Retriever(populated_index)
    results = retriever.retrieve(
        [1, 0], top_k=5, exclude_chunk_id="q", exclude_document_id="doc-b"
    )

    assert [item.chunk_id for item in results] == ["peer-docx"]


def test_empty_index_returns_no_results_and_invalid_queries_error(tmp_path):
    retriever = Retriever(IndexManager(tmp_path / "empty"))

    assert retriever.retrieve([1, 0]) == []
    with pytest.raises(ValueError, match="query"):
        retriever.retrieve([])


def test_retriever_validates_filters_and_peer_parameters(populated_index):
    retriever = Retriever(populated_index)

    with pytest.raises(ValueError, match="Unsupported file_type"):
        retriever.retrieve([1, 0], file_type="txt")
    with pytest.raises(ValueError, match="query_document_id is required"):
        retriever.retrieve([1, 0], exclude_same_document=True)
