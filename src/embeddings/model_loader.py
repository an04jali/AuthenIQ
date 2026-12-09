"""Lazy, process-cached loading for Sentence Transformers models."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from src.core.config import PROJECT_ROOT, load_project_config


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL_CACHE: dict[tuple[str, str, str | None], Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()


class EmbeddingModelLoadError(RuntimeError):
    """Raised when an embedding model cannot be loaded or initialized."""


class SentenceTransformerLoader:
    """Load a Sentence Transformer only when first requested.

    Loaded model instances are cached per model, device, and cache folder for
    this process. This prevents repeated downloads/initialization when multiple
    components request the same model.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        cache_folder: str | Path | None = None,
    ) -> None:
        settings = load_project_config()["settings"]
        embedding_settings = settings["models"]["embeddings"]
        storage_settings = settings["storage"]

        self.model_name = model_name or embedding_settings.get(
            "name", DEFAULT_MODEL_NAME
        )
        self.device = (device or embedding_settings.get("device", "cpu")).lower()
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be either 'cpu' or 'cuda'.")

        configured_cache = cache_folder or storage_settings.get("model_cache_dir")
        self.cache_folder = self._resolve_cache_folder(configured_cache)

    @staticmethod
    def _resolve_cache_folder(cache_folder: str | Path | None) -> Path | None:
        if cache_folder is None:
            return None
        path = Path(cache_folder).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    def load(self) -> Any:
        """Return the cached model, loading it on first use."""
        cache_path = str(self.cache_folder) if self.cache_folder else None
        key = (self.model_name, self.device, cache_path)

        with _MODEL_CACHE_LOCK:
            if key in _MODEL_CACHE:
                return _MODEL_CACHE[key]

            try:
                if self.device == "cuda":
                    import torch

                    if not torch.cuda.is_available():
                        raise EmbeddingModelLoadError(
                            "CUDA was requested, but no CUDA-capable device is "
                            "available. Select device='cpu' or configure CUDA."
                        )

                from sentence_transformers import SentenceTransformer

                kwargs: dict[str, Any] = {"device": self.device}
                if self.cache_folder is not None:
                    self.cache_folder.mkdir(parents=True, exist_ok=True)
                    kwargs["cache_folder"] = str(self.cache_folder)
                model_reference = self.model_name
                # Reuse a model already present in the user's standard Hub
                # cache before asking Sentence Transformers to download into
                # AuthenIQ's configured cache directory.
                try:
                    from huggingface_hub import snapshot_download

                    model_reference = snapshot_download(
                        self.model_name, local_files_only=True
                    )
                except Exception:
                    # If it is not in the default Hub cache, SentenceTransformer
                    # retains its normal configured-cache/download behavior.
                    pass
                model = SentenceTransformer(model_reference, **kwargs)
            except EmbeddingModelLoadError:
                raise
            except Exception as exc:
                raise EmbeddingModelLoadError(
                    f"Could not load embedding model '{self.model_name}' "
                    f"on {self.device}: {exc}. Check that sentence-transformers "
                    "is installed and that the model is available locally or "
                    "can be downloaded."
                ) from exc

            _MODEL_CACHE[key] = model
            return model

    @classmethod
    def clear_cache(cls) -> None:
        """Clear process model references; useful for tests and shutdown."""
        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE.clear()
