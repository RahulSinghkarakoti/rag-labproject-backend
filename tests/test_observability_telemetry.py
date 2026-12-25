import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.prompts import PromptTemplate

from app.rag.generation.base import BaseGenerationProvider
from app.rag.query.base import execute_prompt_chain
from app.schemas.run import RunDetailsResponse


class _DummyProvider(BaseGenerationProvider):
    provider_name = "dummy"

    def __init__(self, model=None, config=None):
        self.config = config or SimpleNamespace(model="dummy-1")
        self.model = model

    def _build_model(self, config):
        return None

    async def ainvoke(self, prompt: str) -> str:
        return "fallback"


def test_run_details_response_includes_retrieval_runs():
    run_id = uuid.uuid4()
    rr_id = uuid.uuid4()
    chunk_id = uuid.uuid4()

    run_obj = SimpleNamespace(
        id=run_id,
        thread_id=uuid.uuid4(),
        input_message_id=None,
        output_message_id=None,
        run_type="chat",
        status="completed",
        started_at=None,
        completed_at=None,
        error=None,
        steps=[],
        model_calls=[],
        retrieval_runs=[
            SimpleNamespace(
                id=rr_id,
                run_id=run_id,
                query="what is rag?",
                retriever_type="hybrid",
                top_k=5,
                results=[
                    SimpleNamespace(
                        id=uuid.uuid4(),
                        chunk_id=chunk_id,
                        rank=1,
                        score=0.91,
                        rerank_score=0.97,
                        metadata_={"rerank_rank": 1, "preview": "RAG stands for..."},
                    )
                ],
            )
        ],
    )

    payload = RunDetailsResponse.model_validate(run_obj)
    assert len(payload.retrieval_runs) == 1
    rr = payload.retrieval_runs[0]
    assert rr.query == "what is rag?"
    assert rr.retriever_type == "hybrid"
    assert len(rr.results) == 1
    assert rr.results[0].chunk_id == chunk_id
    assert rr.results[0].score == 0.91
    assert rr.results[0].rerank_score == 0.97
    assert rr.results[0].metadata["rerank_rank"] == 1


def test_extract_usage_supports_usage_metadata_and_response_metadata():
    msg_usage = AIMessage(
        content="hi",
        usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
    )
    assert BaseGenerationProvider.extract_usage(msg_usage) == {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
    }

    msg_resp = AIMessage(
        content="hi",
        response_metadata={
            "token_usage": {
                "prompt_tokens": 15,
                "completion_tokens": 5,
                "total_tokens": 20,
            }
        },
    )
    assert BaseGenerationProvider.extract_usage(msg_resp) == {
        "input_tokens": 15,
        "output_tokens": 5,
        "total_tokens": 20,
    }

    assert BaseGenerationProvider.extract_usage(AIMessage(content="no usage")) is None


@pytest.mark.asyncio
async def test_astream_with_usage_collects_trailing_usage_chunk():
    chunks = [
        AIMessageChunk(content="Hello "),
        AIMessageChunk(content="world"),
        AIMessageChunk(
            content="",
            usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        ),
    ]

    async def _fake_astream(_prompt):
        for c in chunks:
            yield c

    fake_model = MagicMock()
    fake_model.astream = _fake_astream
    provider = _DummyProvider(model=fake_model)

    usage_out: dict[str, int] = {}
    collected = []
    async for text in provider.astream_with_usage("say hi", usage_out=usage_out):
        collected.append(text)

    assert "".join(collected) == "Hello world"
    assert usage_out == {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}


@pytest.mark.asyncio
async def test_execute_prompt_chain_records_real_tokens_and_llm_model():
    msg = AIMessage(
        content="rewritten query",
        usage_metadata={"input_tokens": 25, "output_tokens": 4, "total_tokens": 29},
    )
    fake_model = GenericFakeChatModel(messages=iter([msg]))
    provider = _DummyProvider(
        model=fake_model,
        config=SimpleNamespace(llm_model="llama-3.3-70b"),
    )
    run_manager = MagicMock()
    run_manager.record_model_call = AsyncMock()

    prompt = PromptTemplate.from_template("Rewrite: {q}")
    result = await execute_prompt_chain(
        prompt=prompt,
        inputs={"q": "test"},
        provider=provider,
        run_manager=run_manager,
        stage_info={"stage": "query_transformation"},
    )

    assert result == "rewritten query"
    run_manager.record_model_call.assert_awaited_once()
    kwargs = run_manager.record_model_call.call_args.kwargs
    assert kwargs["model"] == "llama-3.3-70b"
    assert kwargs["input_tokens"] == 25
    assert kwargs["output_tokens"] == 4
    assert kwargs["total_tokens"] == 29
    assert kwargs["request"]["tokens_estimated"] is False
