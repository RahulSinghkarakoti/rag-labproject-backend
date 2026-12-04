from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from app.rag.generation.base import BaseGenerationProvider
from app.rag.pipeline.query import QueryPipeline


class RecordingProvider(BaseGenerationProvider):
    provider_name = "test"

    def __init__(self):
        self.prompts = []

    def _build_model(self, config):
        return None

    async def ainvoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "generated answer"


class StreamingProvider(RecordingProvider):
    async def astream(self, prompt: str):
        self.prompts.append(prompt)
        yield "generated "
        yield "answer"


@pytest.mark.anyio
async def test_query_pipeline_generates_from_queries_documents_and_memory():
    provider = RecordingProvider()
    thread = MagicMock(id=uuid4(), knowledge_bases=[])
    message = MagicMock(content="What is RAG?", sequence=1)
    db = AsyncMock()
    mock_res = MagicMock()
    mock_res.all.return_value = []
    mock_res.first.return_value = None
    db.scalars.return_value = mock_res
    db.execute.return_value = mock_res
    pipeline = QueryPipeline(
        db=db,
        config={"auto_route": False, "generation": {"model": "gpt-oss-120b", "temperature": 0.1, "max_tokens": 200}},
        run=MagicMock(),
        thread=thread,
        message=message,
        provider=provider,
    )
    async def memory(**kwargs):
        return [{"role": "human", "content": "We discussed embeddings."}]

    pipeline.memory_manager.load = memory

    events = [e async for e in pipeline.execute_stream()]
    complete_event = next(e for e in events if e["type"] == "complete")
    result = complete_event["result"]

    assert result["response"] == "generated answer"
    assert "What is RAG?" in provider.prompts[0]
    assert "We discussed embeddings." in str(provider.prompts[0])


@pytest.mark.anyio
async def test_query_pipeline_streams_and_assembles_response():
    provider = StreamingProvider()
    db = AsyncMock()
    mock_res = MagicMock()
    mock_res.all.return_value = []
    mock_res.first.return_value = None
    db.scalars.return_value = mock_res
    db.execute.return_value = mock_res
    pipeline = QueryPipeline(
        db=db,
        config={"auto_route": False, "generation": {"model": "gpt-oss-120b"}},
        run=MagicMock(),
        thread=MagicMock(id=uuid4(), knowledge_bases=[]),
        message=MagicMock(content="What is RAG?", sequence=1),
        provider=provider,
    )

    events = [event async for event in pipeline.execute_stream()]

    content_events = [event["content"] for event in events if "content" in event]
    assert content_events == ["generated ", "answer"]
    assert events[-1]["type"] == "complete"
    assert events[-1]["result"]["response"] == "generated answer"
