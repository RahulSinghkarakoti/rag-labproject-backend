import logging
import sys
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    pass

from app.core.model_config import SUPPORTED_EMBEDDING_MODELS
from app.rag.embeddings.base import BaseEmbedder
from app.rag.model_registry import ModelRegistry


def __getattr__(name: str):
    if name == "SentenceTransformer":
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _load_model(model_name: str):
    mod = sys.modules.get(__name__)
    loader = mod.__dict__.get("SentenceTransformer") if mod else None
    if loader is not None:
        try:
            from sentence_transformers import SentenceTransformer as RealSentenceTransformer
            if loader is RealSentenceTransformer:
                loader = None
        except ImportError:
            pass
    return ModelRegistry.get_embedding_model(model_name, loader=loader)


_load_model.cache_clear = ModelRegistry.clear_embedding_models


def preload_embedding_models(model_names: list[str] | None = None) -> None:
    for model_name in SUPPORTED_EMBEDDING_MODELS if model_names is None else model_names:
        logger.info("[ModelRegistry] Loading embedding model: %s", model_name)
        _load_model(model_name)


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Sentence Transformer based embedding provider.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.model_name = model_name
        self.model = _load_model(model_name)

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=min(len(texts), 64),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding.tolist()

    def dimension(self) -> int:
        return self.model.get_embedding_dimension()
