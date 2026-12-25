import logging

from app.core.model_config import DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_MODEL
from app.rag.embeddings.base import BaseEmbedder

logger = logging.getLogger(__name__)


class GeminiEmbedder(BaseEmbedder):
    """Google Gemini API embedding provider using langchain-google-genai."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        output_dimensionality: int = DEFAULT_EMBEDDING_DIMENSION,
        batch_size: int = 100,
    ):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self.model_name = model_name
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size
        self._client = GoogleGenerativeAIEmbeddings(model=model_name)

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        return self._client.embed_documents(
            texts,
            batch_size=self.batch_size,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=self.output_dimensionality,
        )

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        return self._client.embed_query(
            text,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=self.output_dimensionality,
        )

    def dimension(self) -> int:
        return self.output_dimensionality
