"""Opt-in smoke test that downloads/loads the configured real model."""

# After installing requirements and allowing the initial model download:
#   set AUTHENIQ_RUN_MODEL_SMOKE=1
#   .venv\Scripts\python.exe -m pytest tests/smoke -v

import os

import numpy as np
import pytest

from src.core.schemas import FileType, TextChunk
from src.embeddings.embedder import TextChunkEmbedder


pytestmark = pytest.mark.skipif(
    os.environ.get("AUTHENIQ_RUN_MODEL_SMOKE") != "1",
    reason="Set AUTHENIQ_RUN_MODEL_SMOKE=1 to load the real model.",
)


def test_real_embedding_model_smoke():
    chunk = TextChunk(
        chunk_id="smoke-chunk",
        document_id="smoke-document",
        file_name="smoke.txt",
        file_type=FileType.DOCX,
        text="A short sentence for embedding smoke testing.",
        chunk_index=0,
    )

    result = TextChunkEmbedder().encode([chunk])

    assert result.vectors.shape[0] == 1
    assert result.vectors.shape[1] > 0
    assert result.vectors.dtype == np.float32
    assert np.linalg.norm(result.vectors[0]) == pytest.approx(1.0, abs=1e-5)
