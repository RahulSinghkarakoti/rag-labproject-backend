import pytest
from app.rag.query.router import (
    AdaptiveQueryRouter,
    DocumentContextSummary,
    RoutingDecision,
)
from app.schemas.thread import ThreadConfig


def test_thread_config_auto_route_default():
    config = ThreadConfig()
    assert config.auto_route is True

    # Test serialization and parsing
    dumped = config.model_dump()
    assert dumped["auto_route"] is True

    loaded = ThreadConfig.model_validate({"auto_route": False})
    assert loaded.auto_route is False

    # Test aliases
    aliased = ThreadConfig.model_validate({"auto_config": True})
    assert aliased.auto_route is True


def test_classify_heuristically_greeting():
    decision = AdaptiveQueryRouter.classify_heuristically("Hello, how are you?")
    assert decision is not None
    assert decision.query_transformation_mode == "none"
    assert decision.retrieval_strategy == "hybrid"
    assert decision.top_k == 2
    assert decision.reranking_enabled is False


def test_classify_heuristically_comparison():
    decision = AdaptiveQueryRouter.classify_heuristically("Compare vector databases with relational databases")
    assert decision is not None
    assert decision.query_transformation_mode == "sub_queries"
    assert decision.retrieval_strategy == "hybrid"
    assert decision.reranking_enabled is True
    assert decision.query_count == 2


def test_classify_heuristically_code_or_sql():
    decision = AdaptiveQueryRouter.classify_heuristically("How to optimize SELECT `users` table?")
    assert decision is not None
    assert decision.retrieval_strategy in ("sparse", "hybrid")


def test_classify_heuristically_pronoun_followup():
    decision = AdaptiveQueryRouter.classify_heuristically(
        "What did it say about that?",
        memory=[{"role": "user", "content": "Tell me about Postgres"}],
    )
    assert decision is not None
    assert decision.query_transformation_mode == "rewrite"


def test_document_context_summary():
    doc1 = DocumentContextSummary(name="report.pdf", mime_type="application/pdf", size_bytes=1048576, status="ready")
    doc2 = DocumentContextSummary(name="main.py", mime_type="text/x-python", size_bytes=2048, status="ready")
    
    summary1 = doc1.to_summary_str()
    summary2 = doc2.to_summary_str()
    assert "report.pdf" in summary1
    assert "1.0 MB" in summary1
    assert "main.py" in summary2


@pytest.mark.asyncio
async def test_route_uses_heuristic_when_matching():
    base_config = ThreadConfig()
    new_config, decision = await AdaptiveQueryRouter.route(
        query="hi there!",
        documents=[],
        memory=[],
        base_config=base_config,
    )
    assert decision.query_transformation_mode == "none"
    assert new_config.query_transformation.mode == "none"
    assert new_config.retrieval.strategy == "hybrid"
    assert new_config.reranking.enabled is False
    assert new_config.auto_route is True


@pytest.mark.asyncio
async def test_route_fallback_on_empty_provider(monkeypatch):
    monkeypatch.setattr(AdaptiveQueryRouter, "resolve_router_provider", lambda fallback_provider=None: None)
    base_config = ThreadConfig()
    new_config, decision = await AdaptiveQueryRouter.route(
        query="explain quantum computing entanglement principles",
        documents=[],
        memory=[],
        base_config=base_config,
        provider=None,
    )
    assert isinstance(new_config, ThreadConfig)
    assert isinstance(decision, RoutingDecision)
    assert new_config.auto_route is True


@pytest.mark.asyncio
async def test_query_pipeline_emits_config_updated():
    from unittest.mock import AsyncMock, MagicMock, patch
    from uuid import uuid4
    from app.models.message import Message
    from app.models.run import Run
    from app.models.thread import Thread
    from app.rag.pipeline.query import QueryPipeline

    db_mock = AsyncMock()
    mock_res = MagicMock()
    mock_res.all.return_value = []
    mock_res.first.return_value = None
    db_mock.scalars.return_value = mock_res
    db_mock.scalar.return_value = None

    provider_mock = MagicMock()
    provider_mock.provider_name = "mock"
    provider_mock.config = MagicMock(model="mock-model")

    async def mock_stream(*args, **kwargs):
        yield "Hello!"

    provider_mock.astream = mock_stream

    run_mock = Run(id=uuid4())
    thread_mock = Thread(id=uuid4(), pipeline_id=uuid4())
    msg_mock = Message(id=uuid4(), content="hi", sequence=1)

    pipeline = QueryPipeline(
        db=db_mock,
        config=ThreadConfig(auto_route=True),
        run=run_mock,
        thread=thread_mock,
        message=msg_mock,
        provider=provider_mock,
    )

    with patch("app.rag.pipeline.query.MemoryManager.load", return_value=[]):
        events = [e async for e in pipeline.execute_stream()]

    config_updated_events = [e for e in events if e.get("type") == "config_updated"]
    assert len(config_updated_events) == 1
    assert "config" in config_updated_events[0]
    assert config_updated_events[0]["config"]["auto_route"] is True
    assert "pipeline_version" in config_updated_events[0]

