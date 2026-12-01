from types import SimpleNamespace
from uuid import uuid4
import pytest
from app.models.message import Message
from app.models.run import Run
from app.models.thread import Thread
from app.rag.pipeline.query import QueryPipeline
from app.schemas.thread import ThreadConfig


class FakeDocument:
    def __init__(self, name="doc.txt", mime_type="text/plain"):
        self.name = name
        self.mime_type = mime_type


class FakeChunk:
    def __init__(self, id_val, content, score=0.8, rerank_score=0.9, doc_name="doc.txt"):
        self.id = id_val
        self.content = content
        self.score = score
        self.rerank_score = rerank_score
        self.document = FakeDocument(name=doc_name)


class FakeRunStep:
    def __init__(self, step_type, sequence, input_data=None, config=None, parent_step_id=None):
        self.id = uuid4()
        self.run_id = uuid4()
        self.parent_step_id = parent_step_id
        self.step_type = step_type
        self.sequence = sequence
        self.status = "running"
        self.input = input_data
        self.output = None
        self.config = config
        self.error = None
        self.started_at = None
        self.completed_at = None
        self.metadata_ = {}


class FakeRunManager:
    def __init__(self):
        self.steps = []
        self._seq = 0

    async def start_step(self, step_type: str, input_data=None, config=None, parent_step_id=None):
        self._seq += 1
        step = FakeRunStep(step_type, self._seq, input_data, config, parent_step_id)
        self.steps.append(step)
        return step

    async def complete_step(self, step: FakeRunStep, output_data=None, metadata=None):
        step.status = "completed"
        step.output = output_data
        step.metadata_ = metadata or {}
        return step

    async def fail_step(self, step: FakeRunStep, error_message: str):
        step.status = "failed"
        step.error = {"message": error_message}
        return step

    async def record_model_call(self, **kwargs):
        pass

    async def record_retrieval(self, **kwargs):
        pass

    async def record_rerank(self, **kwargs):
        pass


class FakeStreamingProvider:
    provider_name = "test"
    config = SimpleNamespace(model="test-model")

    async def astream(self, prompt):
        yield "Comparison answer"

    async def ainvoke_safe(self, prompt):
        return "Comparison answer"


class FakeDB:
    async def scalars(self, query):
        class Result:
            def all(self):
                return []
        return Result()


@pytest.mark.anyio
async def test_subquery_isolation_and_round_robin_fusion():
    db = FakeDB()
    thread_id = uuid4()
    run = Run(thread_id=thread_id, run_type="chat")
    run.id = uuid4()
    thread = Thread(id=thread_id, user_id=1, title="Test Subquery Thread")
    message = Message(thread_id=thread_id, role="user", content="Compare Nvidia and AMD")
    message.id = uuid4()

    run_manager = FakeRunManager()
    provider = FakeStreamingProvider()

    config = ThreadConfig.model_validate({
        "auto_route": False,
        "query_transformation": {"mode": "sub_queries", "query_count": 2},
        "retrieval": {"top_k": 4},
        "reranking": {"enabled": True, "top_n": 4},
    })

    pipeline = QueryPipeline(
        db=db,
        config=config,
        run=run,
        thread=thread,
        message=message,
        provider=provider,
        run_manager=run_manager,
    )

    # Mock transformation to return 2 subqueries
    subqueries = ["Nvidia Q3 revenue and margins", "AMD Q3 revenue and margins"]
    pipeline._process_query = lambda q, m: __import__("asyncio").sleep(0, result=subqueries)

    # Mock retrieval per subquery
    async def mock_retrieve(queries):
        q = queries[0]
        if "Nvidia" in q:
            return [
                FakeChunk(uuid4(), "Nvidia Q3 revenue is $35B", 0.9, 0.95, "nvidia.pdf"),
                FakeChunk(uuid4(), "Nvidia gross margin is 75%", 0.85, 0.90, "nvidia.pdf"),
            ]
        else:
            return [
                FakeChunk(uuid4(), "AMD Q3 revenue is $6.8B", 0.88, 0.92, "amd.pdf"),
                FakeChunk(uuid4(), "AMD gross margin is 50%", 0.82, 0.88, "amd.pdf"),
            ]

    pipeline._retrieve = mock_retrieve

    # Mock rerank to return docs as is with scores
    async def mock_rerank(queries, docs, target_query=None):
        return docs

    pipeline._rerank = mock_rerank

    events = []
    async for event in pipeline.execute_stream():
        events.append(event)

    step_types = [s.step_type for s in run_manager.steps]

    # Verify step types: transformation -> parallel subquery retrievals & rerankings -> fusion -> generation
    assert step_types[0] == "memory"
    assert step_types[1] == "transformation"
    assert step_types.count("retrieval") == 2
    assert step_types.count("reranking") == 2
    assert step_types[-2] == "fusion"
    assert step_types[-1] == "generation"
    assert len(step_types) == 8

    # Check retrieval inputs have subquery tracking
    retrieval_steps = sorted(
        [s for s in run_manager.steps if s.step_type == "retrieval"],
        key=lambda s: s.input["subquery_index"],
    )
    assert len(retrieval_steps) == 2
    assert retrieval_steps[0].input["subquery_index"] == 1
    assert retrieval_steps[0].input["total_subqueries"] == 2
    assert "Nvidia" in retrieval_steps[0].input["query"]

    assert retrieval_steps[1].input["subquery_index"] == 2
    assert retrieval_steps[1].input["total_subqueries"] == 2
    assert "AMD" in retrieval_steps[1].input["query"]

    # Check fusion output contains round robin interleaved results
    fusion_step = next(s for s in run_manager.steps if s.step_type == "fusion")
    assert fusion_step.output["fusion_method"] == "round_robin_interleaving"
    fused_docs = fusion_step.output["fused_documents"]
    assert len(fused_docs) == 4
    # Round-robin interleaved: Nvidia doc 0, AMD doc 0, Nvidia doc 1, AMD doc 1
    assert "Nvidia" in fused_docs[0]["snippet"]
    assert "AMD" in fused_docs[1]["snippet"]
    assert "Nvidia" in fused_docs[2]["snippet"]
    assert "AMD" in fused_docs[3]["snippet"]


@pytest.mark.anyio
async def test_multi_query_rrf_fusion():
    db = FakeDB()
    thread_id = uuid4()
    run = Run(thread_id=thread_id, run_type="chat")
    run.id = uuid4()
    thread = Thread(id=thread_id, user_id=1, title="Test MultiQuery Thread")
    message = Message(thread_id=thread_id, role="user", content="Explain attention sinks")
    message.id = uuid4()

    run_manager = FakeRunManager()
    provider = FakeStreamingProvider()

    config = ThreadConfig.model_validate({
        "auto_route": False,
        "query_transformation": {"mode": "multi_query", "query_count": 2},
        "retrieval": {"top_k": 4},
        "reranking": {"enabled": False},  # Test with reranking disabled to verify pure RRF
    })

    pipeline = QueryPipeline(
        db=db,
        config=config,
        run=run,
        thread=thread,
        message=message,
        provider=provider,
        run_manager=run_manager,
    )

    queries = ["Explain attention sinks", "Initial token bias in streaming transformers"]
    pipeline._process_query = lambda q, m: __import__("asyncio").sleep(0, result=queries)

    shared_chunk = FakeChunk(uuid4(), "Seminal Attention Sink Paper chunk", 0.9, 0.9)
    p1_only = FakeChunk(uuid4(), "P1 unique chunk", 0.8, 0.8)
    p2_only = FakeChunk(uuid4(), "P2 unique chunk", 0.8, 0.8)

    async def mock_retrieve(q_list):
        q = q_list[0]
        if "Initial" in q:
            return [shared_chunk, p2_only]
        return [shared_chunk, p1_only]

    pipeline._retrieve = mock_retrieve

    events = []
    async for event in pipeline.execute_stream():
        events.append(event)

    step_types = [s.step_type for s in run_manager.steps]
    # In multi_query with reranking disabled: memory, transformation, retrieval 1, retrieval 2, fusion, generation
    assert step_types == [
        "memory",
        "transformation",
        "retrieval",
        "retrieval",
        "fusion",
        "generation",
    ]

    fusion_step = next(s for s in run_manager.steps if s.step_type == "fusion")
    assert fusion_step.output["fusion_method"] == "reciprocal_rank_fusion"
    fused_docs = fusion_step.output["fused_documents"]
    # Shared chunk appeared in both and should be Rank 1
    assert str(fused_docs[0]["id"]) == str(shared_chunk.id)


@pytest.mark.anyio
async def test_single_query_legacy_path_unchanged():
    db = FakeDB()
    thread_id = uuid4()
    run = Run(thread_id=thread_id, run_type="chat")
    run.id = uuid4()
    thread = Thread(id=thread_id, user_id=1, title="Test Single Query Thread")
    message = Message(thread_id=thread_id, role="user", content="Single question")
    message.id = uuid4()

    run_manager = FakeRunManager()
    provider = FakeStreamingProvider()

    config = ThreadConfig.model_validate({
        "auto_route": False,
        "query_transformation": {"mode": "none"},
        "retrieval": {"top_k": 4},
        "reranking": {"enabled": True},
    })

    pipeline = QueryPipeline(
        db=db,
        config=config,
        run=run,
        thread=thread,
        message=message,
        provider=provider,
        run_manager=run_manager,
    )

    pipeline._process_query = lambda q, m: __import__("asyncio").sleep(0, result=["Single question"])
    pipeline._retrieve = lambda q: __import__("asyncio").sleep(0, result=[FakeChunk(uuid4(), "Single chunk")])
    pipeline._rerank = lambda q, d, **kw: __import__("asyncio").sleep(0, result=d)

    events = []
    async for event in pipeline.execute_stream():
        events.append(event)

    step_types = [s.step_type for s in run_manager.steps]
    # Single query path has no fusion step
    assert step_types == [
        "memory",
        "transformation",
        "retrieval",
        "reranking",
        "generation",
    ]


def test_learning_defaults():
    cfg = ThreadConfig()
    assert cfg.query_transformation.query_count == 2
    assert cfg.retrieval.top_k == 4
    assert cfg.retrieval.fetch_k == 8
    assert cfg.reranking.top_n == 4
    assert cfg.reranking.top_k == 4
    assert cfg.generation.max_tokens == 600
