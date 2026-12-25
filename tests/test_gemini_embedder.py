from unittest.mock import MagicMock, patch

import pytest

from app.core.model_config import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    validate_embedding_model,
)
from app.rag.embeddings import GeminiEmbedder


def test_validate_embedding_model_allows_only_gemini():
    assert validate_embedding_model(DEFAULT_EMBEDDING_MODEL) == "gemini-embedding-001"
    with pytest.raises(ValueError, match="Unsupported embedding model"):
        validate_embedding_model("all-MiniLM-L6-v2")


@patch("langchain_google_genai.GoogleGenerativeAIEmbeddings")
def test_gemini_embedder_documents_query_and_dimension(mock_client_cls):
    mock_client = MagicMock()
    mock_client.embed_documents.return_value = [[0.1] * 3072, [0.2] * 3072]
    mock_client.embed_query.return_value = [0.3] * 3072
    mock_client_cls.return_value = mock_client

    embedder = GeminiEmbedder()

    assert embedder.dimension() == DEFAULT_EMBEDDING_DIMENSION == 3072
    assert embedder.embed_documents([]) == []
    mock_client.embed_documents.assert_not_called()

    docs_vecs = embedder.embed_documents(["hello", "world"])
    assert len(docs_vecs) == 2
    mock_client.embed_documents.assert_called_once_with(
        ["hello", "world"],
        batch_size=100,
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=3072,
    )

    query_vec = embedder.embed_query("search")
    assert len(query_vec) == 3072
    mock_client.embed_query.assert_called_once_with(
        "search",
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=3072,
    )
