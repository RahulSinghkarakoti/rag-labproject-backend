from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.model_config import validate_reranking_model
from app.rag.reranking import JinaReranker, rerank_documents


def test_validate_reranking_model_allows_cloud_and_local():
    assert validate_reranking_model("jina-reranker-v2-base-multilingual") == "jina-reranker-v2-base-multilingual"
    assert validate_reranking_model("cross-encoder/ms-marco-MiniLM-L-6-v2") == "cross-encoder/ms-marco-MiniLM-L-6-v2"


@patch("app.rag.reranking.reranker.httpx.Client")
def test_jina_reranker_scores_and_orders(mock_client_cls):
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "results": [
            {"index": 0, "relevance_score": 0.2},
            {"index": 1, "relevance_score": 0.9},
        ]
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = mock_response
    mock_client_cls.return_value = mock_client

    docs = [SimpleNamespace(content="first"), SimpleNamespace(content="second")]
    reranker = JinaReranker(
        model="jina-reranker-v2-base-multilingual",
        top_k=2,
        score_threshold=None,
        return_documents=True,
        api_key="jina_test_key",
    )

    ranked = reranker.rerank(["query"], docs)
    assert [d.content for d in ranked] == ["second", "first"]
    assert ranked[0].rerank_score == 0.9


@patch("app.rag.reranking.reranker.CrossEncoderReranker")
@patch("app.rag.reranking.reranker.JinaReranker.rerank", side_effect=RuntimeError("rate limited"))
def test_rerank_documents_falls_back_to_local_on_cloud_error(mock_jina_rerank, mock_local_cls):
    docs = [SimpleNamespace(content="doc1")]
    mock_local_instance = MagicMock()
    mock_local_instance.rerank.return_value = docs
    mock_local_cls.return_value = mock_local_instance

    config = SimpleNamespace(
        model="jina-reranker-v2-base-multilingual",
        top_n=4,
        top_k=4,
        batch_size=16,
        score_threshold=None,
        return_documents=True,
    )

    result = rerank_documents(["query"], docs, config)
    assert result == docs
    mock_jina_rerank.assert_called_once()
    mock_local_cls.assert_called_once()
    mock_local_instance.rerank.assert_called_once_with(["query"], docs)
