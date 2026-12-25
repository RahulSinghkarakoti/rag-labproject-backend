import json
from unittest.mock import patch

from app.rag.query.router import AdaptiveQueryRouter, RoutingDecision
from app.schemas.thread import ThreadConfig


def test_parse_llm_json_clamps_and_normalizes():
    raw = json.dumps({
        "reasoning": "Comparative query",
        "query_transformation_mode": "sub_queries",
        "query_count": 4,
        "include_original": False,
        "retrieval_strategy": "mmr",
        "top_k": 12,
        "fetch_k": 5,  # smaller than top_k -> should clamp up to top_k
        "alpha": 1.8,  # > 1.0 -> clamp to 1.0
        "mmr_lambda": -0.3,  # < 0.0 -> clamp to 0.0
        "reranking_enabled": True,
        "rerank_top_n": 20,  # > top_k -> clamp to top_k
        "temperature": 3.0,  # > 2.0 -> clamp to 2.0
    })

    decision = AdaptiveQueryRouter._parse_llm_json(raw)
    assert decision is not None
    assert decision.query_transformation_mode == "sub_queries"
    assert decision.query_count == 4
    assert decision.include_original is False
    assert decision.retrieval_strategy == "mmr"
    assert decision.top_k == 12
    assert decision.fetch_k == 12
    assert decision.alpha == 1.0
    assert decision.mmr_lambda == 0.0
    assert decision.rerank_top_n == 12
    assert decision.temperature == 2.0


def test_parse_llm_json_forces_single_query_for_none_mode():
    raw = json.dumps({
        "reasoning": "Simple lookup",
        "query_transformation_mode": "none",
        "query_count": 5,
        "retrieval_strategy": "hybrid",
        "top_k": 6,
        "fetch_k": 16,
        "rerank_top_n": 4,
    })

    decision = AdaptiveQueryRouter._parse_llm_json(raw)
    assert decision is not None
    assert decision.query_count == 1


def test_apply_decision_updates_all_routed_fields():
    base = ThreadConfig()
    decision = RoutingDecision(
        reasoning="Test",
        query_transformation_mode="multi_query",
        query_count=3,
        include_original=True,
        retrieval_strategy="mmr",
        top_k=10,
        fetch_k=24,
        alpha=0.7,
        mmr_lambda=0.4,
        reranking_enabled=True,
        rerank_top_n=5,
        temperature=0.3,
    )

    updated = AdaptiveQueryRouter._apply_decision(base, decision)
    assert updated.auto_route is True
    assert updated.query_transformation.mode == "multi_query"
    assert updated.query_transformation.query_count == 3
    assert updated.query_transformation.include_original is True
    assert updated.retrieval.strategy == "mmr"
    assert updated.retrieval.top_k == 10
    assert updated.retrieval.fetch_k == 24
    assert updated.retrieval.alpha == 0.7
    assert updated.retrieval.mmr_lambda == 0.4
    assert updated.reranking.enabled is True
    assert updated.reranking.top_n == 5
    assert updated.reranking.top_k == 5
    assert updated.generation.temperature == 0.3


def test_resolve_router_provider_uses_google_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")

    with patch("app.rag.generation.factory.provider_model_factory.registry.get", return_value="gemini-client") as mock_get:
        provider = AdaptiveQueryRouter.resolve_router_provider()
        assert provider == "gemini-client"
        mock_get.assert_called_once()
        assert mock_get.call_args[0][0] == "gemini"
