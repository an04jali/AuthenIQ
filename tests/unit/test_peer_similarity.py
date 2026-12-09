import numpy as np
import pytest

from src.core.schemas import FileType, SourceLocation, SourceType, TextChunk
from src.detection.exact_match import ExactMatchDetector
from src.detection.peer_similarity import PeerSimilarityAnalyzer
from src.detection.semantic_match import SemanticMatchDetector
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.index_manager import IndexManager
from src.indexing.retriever import Retriever


def chunk(chunk_id, document_id, text, token_count=0, index=0):
    return TextChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        file_name=f"{document_id}.pdf",
        file_type=FileType.PDF,
        text=text,
        chunk_index=index,
        token_count=token_count,
        location=SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=index + 1),
    )


def batch(chunks, vectors):
    return EmbeddingBatch(
        chunk_ids=tuple(item.chunk_id for item in chunks),
        vectors=np.asarray(vectors, dtype=np.float32),
    )


def test_weighted_document_and_per_peer_similarity_math(tmp_path):
    query_chunks = [
        chunk("q1", "query", "unique first passage here", token_count=4),
        chunk("q2", "query", "unique second passage is longer", token_count=6, index=1),
    ]
    peer_chunks = [
        chunk("a1", "peer-a", "different wording from peer alpha"),
        chunk("b1", "peer-b", "different wording from peer beta"),
    ]
    manager = IndexManager(tmp_path / "index")
    manager.add(peer_chunks, batch(peer_chunks, [[0.8, 0.6], [0.6, 0.8]]))
    semantic = SemanticMatchDetector(Retriever(manager), threshold=0.5, top_k=5)
    result = PeerSimilarityAnalyzer(semantic).analyze(
        query_chunks, batch(query_chunks, [[1, 0], [0, 1]])
    )

    # q1 best=0.8 and q2 best=0.8; (4*.8 + 6*.8)/(4+6) * 100 = 80.
    assert result.similarity_percentage == pytest.approx(80.0, abs=1e-5)
    by_peer = {peer.matched_document_id: peer for peer in result.matched_documents}
    # peer-a: (4*.8 + 6*.6)/10 * 100; peer-b: (4*.6 + 6*.8)/10 * 100.
    assert by_peer["peer-a"].similarity_percentage == pytest.approx(68.0, abs=1e-5)
    assert by_peer["peer-b"].similarity_percentage == pytest.approx(72.0, abs=1e-5)
    assert len(result.matches) == 4
    assert all(match.query_document_id == "query" for match in result.matches)
    assert 0 <= result.similarity_percentage <= 100


def test_exact_and_semantic_same_pair_are_counted_once(tmp_path):
    copied_text = "A sufficiently long copied passage for exact detection."
    query = chunk("q", "query", copied_text, token_count=8)
    peer = chunk("p", "peer", copied_text, token_count=8)
    manager = IndexManager(tmp_path / "index")
    manager.add([peer], batch([peer], [[1, 0]]))
    analyzer = PeerSimilarityAnalyzer(
        SemanticMatchDetector(Retriever(manager), threshold=0.5),
        ExactMatchDetector(min_characters=20),
    )

    result = analyzer.analyze([query], batch([query], [[1, 0]]))

    assert len(result.matches) == 1
    assert result.matches[0].match_type == "exact"
    assert result.similarity_percentage == pytest.approx(100.0)


def test_empty_and_invalid_peer_inputs(tmp_path):
    manager = IndexManager(tmp_path / "index")
    analyzer = PeerSimilarityAnalyzer(SemanticMatchDetector(Retriever(manager)))
    empty = EmbeddingBatch(chunk_ids=(), vectors=np.empty((0, 0), dtype=np.float32))
    assert analyzer.analyze([], empty).similarity_percentage == 0.0

    with pytest.raises(ValueError, match="Empty document chunks"):
        analyzer.analyze([], batch([chunk("q", "d", "x")], [[1, 0]]))
    with pytest.raises(TypeError, match="TextChunk"):
        analyzer.analyze(["bad"], empty)

    two_docs = [chunk("a", "one", "one"), chunk("b", "two", "two")]
    with pytest.raises(ValueError, match="one document"):
        analyzer.analyze(two_docs, batch(two_docs, [[1, 0], [0, 1]]))
