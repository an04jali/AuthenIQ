from types import SimpleNamespace

import numpy as np
import pytest
from src.core.schemas import FileType, TextChunk
from src.embeddings.embedder import EmbeddingError, TextChunkEmbedder
from src.embeddings.model_loader import (
    EmbeddingModelLoadError,
    SentenceTransformerLoader,
)


@pytest.fixture(autouse=True)
def clear_model_cache():
    SentenceTransformerLoader.clear_cache()
    yield
    SentenceTransformerLoader.clear_cache()


def make_chunk(chunk_id="chunk-1", text="A sample passage"):
    return TextChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        file_name="sample.pdf",
        file_type=FileType.PDF,
        text=text,
        chunk_index=0,
    )


class FakeModel:
    def __init__(self, vectors=None, error=None):
        self.vectors = vectors
        self.error = error
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        if self.error:
            raise self.error
        if self.vectors is not None:
            return self.vectors
        return np.array([[3.0, 4.0] for _ in texts], dtype=np.float64)


def test_model_loading_is_lazy_and_cached_across_loaders(monkeypatch, tmp_path):
    constructed = []

    class FakeSentenceTransformer:
        def __init__(self, model_name, **kwargs):
            constructed.append((model_name, kwargs))

    monkeypatch.setitem(
        __import__("sys").modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )
    first = SentenceTransformerLoader(
        model_name="test-model", device="cpu", cache_folder=tmp_path
    )
    second = SentenceTransformerLoader(
        model_name="test-model", device="cpu", cache_folder=tmp_path
    )

    assert constructed == []
    loaded_once = first.load()
    loaded_twice = second.load()

    assert loaded_once is loaded_twice
    assert len(constructed) == 1
    assert constructed[0][0] == "test-model"
    assert constructed[0][1]["device"] == "cpu"


def test_model_loader_reports_initialization_error(monkeypatch):
    def fail_to_load(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setitem(
        __import__("sys").modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=fail_to_load),
    )

    with pytest.raises(EmbeddingModelLoadError, match="Check that sentence"):
        SentenceTransformerLoader(
            model_name="unavailable-model", cache_folder=None
        ).load()


def test_model_loader_rejects_unknown_device():
    with pytest.raises(ValueError, match="cpu.*cuda"):
        SentenceTransformerLoader(device="tpu")


def test_model_loader_cuda_error_is_clear(monkeypatch):
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )

    with pytest.raises(EmbeddingModelLoadError, match="no CUDA-capable device"):
        SentenceTransformerLoader(device="cuda", cache_folder=None).load()


def test_batch_encoding_preserves_ids_and_uses_batch_size():
    model = FakeModel()
    embedder = TextChunkEmbedder(model_loader=SimpleNamespace(load=lambda: model), batch_size=2)

    result = embedder.encode([make_chunk("first"), make_chunk("second")])

    assert result.chunk_ids == ("first", "second")
    assert result.as_dict()["first"].tolist() == pytest.approx([0.6, 0.8])
    assert model.calls[0][0] == ["A sample passage", "A sample passage"]
    assert model.calls[0][1]["batch_size"] == 2
    assert model.calls[0][1]["convert_to_numpy"] is True


def test_empty_input_returns_consistent_empty_batch_without_loading_model():
    loader = SimpleNamespace(load=lambda: pytest.fail("model should not load"))
    result = TextChunkEmbedder(model_loader=loader).encode([])

    assert result.chunk_ids == ()
    assert result.vectors.shape == (0, 0)
    assert result.vectors.dtype == np.float32


def test_vectors_are_normalized_float32_and_have_expected_shape():
    model = FakeModel(vectors=[[1, 2, 2], [2, 0, 0]])
    result = TextChunkEmbedder(model_loader=SimpleNamespace(load=lambda: model)).encode(
        [make_chunk("one"), make_chunk("two")]
    )

    assert result.vectors.shape == (2, 3)
    assert result.vectors.dtype == np.float32
    assert result.vectors.flags.c_contiguous
    np.testing.assert_allclose(np.linalg.norm(result.vectors, axis=1), [1.0, 1.0])


def test_duplicate_chunk_ids_are_rejected_before_model_loading():
    loader = SimpleNamespace(load=lambda: pytest.fail("model should not load"))
    embedder = TextChunkEmbedder(model_loader=loader)

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        embedder.encode([make_chunk("same"), make_chunk("same")])


def test_invalid_chunk_input_is_rejected():
    embedder = TextChunkEmbedder(model_loader=SimpleNamespace())

    with pytest.raises(TypeError, match="sequence of TextChunk"):
        embedder.encode("not a chunk list")
    with pytest.raises(TypeError, match=r"chunks\[0\]"):
        embedder.encode(["not a TextChunk"])
    with pytest.raises(ValueError, match="empty chunk_id"):
        embedder.encode([make_chunk(chunk_id="   ", text="something")])
    with pytest.raises(ValueError, match="contains no text"):
        embedder.encode([make_chunk(text="   ")])


@pytest.mark.parametrize(
    "returned, message",
    [
        ([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], "invalid shape"),
        ([[1.0, 2.0], [3.0, 4.0]], "invalid shape"),
        ([[0.0, 0.0]], "zero-length"),
        ([[float("nan"), 1.0]], "non-finite"),
    ],
)
def test_invalid_model_outputs_raise_clear_errors(returned, message):
    model = FakeModel(vectors=returned)
    embedder = TextChunkEmbedder(model_loader=SimpleNamespace(load=lambda: model))

    with pytest.raises(EmbeddingError, match=message):
        embedder.encode([make_chunk()])


def test_model_encoding_error_is_wrapped():
    model = FakeModel(error=RuntimeError("encoder failure"))
    embedder = TextChunkEmbedder(model_loader=SimpleNamespace(load=lambda: model))

    with pytest.raises(EmbeddingError, match="encoder failure"):
        embedder.encode([make_chunk()])


def test_invalid_batch_size_is_rejected():
    with pytest.raises(ValueError, match="batch_size"):
        TextChunkEmbedder(model_loader=SimpleNamespace(), batch_size=0)
