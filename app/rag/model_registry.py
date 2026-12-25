"""Process-local registry for heavyweight reranking models."""

from collections.abc import Callable
from threading import RLock
from typing import Any


class ModelRegistry:
    reranking_models: dict[str, Any] = {}
    _lock = RLock()

    @classmethod
    def get_reranking_model(cls, model_name: str, loader: Callable[[str], Any] | None = None) -> Any:
        with cls._lock:
            if model_name not in cls.reranking_models:
                if loader is None:
                    import os

                    import torch
                    from sentence_transformers import CrossEncoder

                    from app.core.config import settings

                    # Limit PyTorch CPU worker threads to avoid context switching thrashing
                    cpu_count = os.cpu_count() or 4
                    torch.set_num_threads(min(4, cpu_count))

                    token = getattr(settings, "HF_TOKEN", None)
                    cls.reranking_models[model_name] = CrossEncoder(model_name, token=token)
                else:
                    cls.reranking_models[model_name] = loader(model_name)
            return cls.reranking_models[model_name]

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls.reranking_models.clear()

    @classmethod
    def clear_reranking_models(cls) -> None:
        with cls._lock:
            cls.reranking_models.clear()


model_registry = ModelRegistry

__all__ = ["ModelRegistry", "model_registry"]
