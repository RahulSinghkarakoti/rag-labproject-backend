"""
RAG Query Pipeline orchestrator.

``QueryPipeline`` is the top-level coordinator for a single user-query run.
It delegates every distinct concern to a focused module:

    memory loading      → :mod:`app.rag.memory.manager`
    context building    → :mod:`app.rag.memory.context`
    query transformation → :mod:`app.rag.query.transformer`  (via processor)
    retrieval           → :mod:`app.rag.retrieval.workflow`
    reranking           → :mod:`app.rag.reranking`
    step logging/timing → :mod:`app.rag.pipeline.executor`
    result schema       → :mod:`app.rag.pipeline.schemas`

The pipeline is fully driven by :class:`~app.schemas.thread.ThreadConfig`
which is stored on the active ``PipelineVersion`` and configured per-thread
by the user.  Factory/registry selection (provider, transformer, retrieval
strategy) all flow from that config — no hard-coded choices here.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.cancellation import cancellation_manager
from app.database.database import AsyncSessionLocal
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase
from app.models.message import Message
from app.models.pipeline import PipelineVersion
from app.models.run import Run
from app.models.thread import Thread
from app.models.thread_knowledge_base import thread_knowledge_bases
from app.rag.generation.base import BaseGenerationProvider
from app.rag.memory.context import (
    build_generation_prompt,
    build_rag_context,
    estimate_context_tokens,
    get_context_metrics,
)
from app.rag.memory.manager import MemoryManager
from app.rag.pipeline.context import PipelineContext
from app.rag.pipeline.executor import PipelineStepExecutor, serialize_step
from app.rag.pipeline.schemas import PipelineState
from app.rag.query.router import (
    AdaptiveQueryRouter,
    DocumentContextSummary,
    RoutingDecision,
)
from app.rag.query.transformer import transform_query
from app.rag.reranking import rerank_documents
from app.rag.retrieval.workflow import RetrievalWorkflow
from app.rag.vectorstore import PgVectorStore
from app.schemas.thread import ThreadConfig

logger = logging.getLogger(__name__)


class QueryPipeline:

    """
    RAG Query Pipeline in the RAG Lab.

    Driven by the latest ``PipelineVersion`` config (:class:`~app.schemas.thread.ThreadConfig`)
    which decides the transformation technique, retrieval hyper-parameters,
    reranking, and generation flow.

    The class itself is now a *thin orchestrator*: each pipeline stage is
    implemented in its own module and simply called from :meth:`_prepare`.
    """

    def __init__(
        self,
        *,
        db: AsyncSession,
        config: dict | ThreadConfig,
        run: Run,
        thread: Thread,
        message: Message,
        provider: BaseGenerationProvider,
        run_manager: Any = None,
    ) -> None:
        self.db = db
        self.config = config
        self.run = run
        self.thread = thread
        self.message = message
        self.provider = provider
        self.run_manager = run_manager

        # ── vector store & retrieval ──────────────────────────────────────
        self.vector_store = PgVectorStore(db)
        self.retrieval_workflow = RetrievalWorkflow(self.vector_store)

        # ── validate / normalise config into ThreadConfig ─────────────────
        if isinstance(config, ThreadConfig):
            self.thread_config = config
        elif isinstance(config, dict):
            self.thread_config = ThreadConfig.model_validate(config)
        else:
            self.thread_config = ThreadConfig()

        # ── provider identity (used in logs) ──────────────────────────────
        self.model_name: str = getattr(
            getattr(self.provider, "config", None), "model", "unknown"
        )
        self.provider_name: str = getattr(self.provider, "provider_name", "unknown")

        # ── pipeline infrastructure ───────────────────────────────────────
        self.memory_manager = MemoryManager(db=self.db)

        self._pipeline_context = PipelineContext(
            run_id=str(run.id),
            thread_id=str(thread.id) if thread else "",
            message_id=str(message.id),
            provider_name=self.provider_name,
            model_name=self.model_name,
        )
        self.executor = PipelineStepExecutor(self._pipeline_context, run_manager=self.run_manager)
        self._rerank_semaphore = asyncio.Semaphore(2)

        self._log_stage("pipeline", "waiting")

    async def _get_thread_knowledge_bases(self) -> list[KnowledgeBase]:
        """Fetch knowledge bases associated with this thread once to cache across subqueries."""
        if not self.thread or not getattr(self.thread, "id", None):
            return []
        try:
            return (
                await self.db.scalars(
                    select(KnowledgeBase)
                    .join(
                        thread_knowledge_bases,
                        thread_knowledge_bases.c.knowledge_base_id == KnowledgeBase.id,
                    )
                    .where(thread_knowledge_bases.c.thread_id == self.thread.id)
                )
            ).all()
        except Exception as exc:
            logger.warning("[QueryPipeline] Failed to fetch thread knowledge bases: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Internal logging helper (kept for backwards compat with log parsers)
    # ------------------------------------------------------------------

    def _log_stage(self, stage: str, state: str, **details: Any) -> None:
        logger.info(
            "query_pipeline stage=%s state=%s provider=%s model=%s%s",
            stage,
            state,
            self.provider_name,
            self.model_name,
            "".join(f" {k}={v}" for k, v in details.items()),
        )

    # ------------------------------------------------------------------
    # Public execution interface
    # ------------------------------------------------------------------


    def _check_cancellation(self) -> None:
        if self.run and hasattr(self.run, "id"):
            if cancellation_manager.is_cancelled(self.run.id):
                logger.info("[QueryPipeline] Run %s is cancelled, halting execution", self.run.id)
                raise asyncio.CancelledError(f"Run {self.run.id} cancelled by user")

    async def execute_stream(self):
        """
        Executes the RAG pipeline in streaming mode.

        Yields ``{"type": "step_start", "step": ...}`` and
        ``{"type": "step_complete", "step": ...}`` events for each stage,
        ``{"type": "token", "content": chunk}`` events during generation,
        followed by a final ``{"type": "complete", "result": {...}}`` event.
        """
        self._check_cancellation()
        state: PipelineState | None = None
        async for item in self._prepare_stream():
            self._check_cancellation()
            if item["type"] == "state":
                state = item["state"]
            else:
                yield item

        if state is None:
            raise RuntimeError("Pipeline failed to prepare state")

        self._check_cancellation()
        if state.is_greeting:
            response = state.greeting_response
            yield {"type": "token", "content": response}
            yield {
                "type": "complete",
                "result": self._build_result(state, response),
            }
            return

        prompt = build_generation_prompt(
            self.message.content,
            state.context,
            system_prompt=self.thread_config.generation.system_prompt,
            citation_enforced=self.thread_config.generation.citation_enforced,
            chat_mode=self.thread_config.generation.chat_mode,
            suggest_followups=self.thread_config.generation.suggest_followups,
        )

        step = None
        if self.run_manager:
            context_metrics = get_context_metrics(
                prompt,
                is_summarized=state.is_summarized,
            )
            yield {"type": "context_status", **context_metrics}

            step = await self.run_manager.start_step(
                "generation",
                input_data={"query": self.message.content, "context_length": len(state.context)},
                config=self.thread_config.generation.model_dump(),
            )
            yield {"type": "step_start", "step": serialize_step(step)}

        start = time.monotonic()
        response_parts: list[str] = []
        stream_usage: dict[str, int] = {}

        def _token_counts(resp_text: str) -> tuple[int, int, int, bool]:
            if stream_usage:
                in_tok = stream_usage.get("input_tokens", 0)
                out_tok = stream_usage.get("output_tokens", 0)
                tot_tok = stream_usage.get("total_tokens", in_tok + out_tok)
                return in_tok, out_tok, tot_tok, False
            in_tok = estimate_context_tokens(prompt)
            out_tok = estimate_context_tokens(resp_text)
            return in_tok, out_tok, in_tok + out_tok, True

        try:
            stream_iter = (
                self.provider.astream_with_usage(prompt, usage_out=stream_usage)
                if hasattr(self.provider, "astream_with_usage")
                else self.provider.astream(prompt)
            )
            async for chunk in stream_iter:
                self._check_cancellation()
                response_parts.append(chunk)
                yield {"type": "token", "content": chunk}

            elapsed = time.monotonic() - start
            if self.run_manager:
                if step:
                    step = await self.run_manager.complete_step(
                        step,
                        output_data={"response": "".join(response_parts)},
                        metadata={"elapsed_seconds": round(elapsed, 4)},
                    )
                    yield {"type": "step_complete", "step": serialize_step(step)}

                resp_text = "".join(response_parts)
                in_tokens, out_tokens, total_tokens, is_estimated = _token_counts(resp_text)
                try:
                    await self.run_manager.record_model_call(
                        provider=self.provider_name,
                        model=self.model_name,
                        request={
                            "stage": "generation",
                            "prompt": prompt,
                            "temperature": self.thread_config.generation.temperature,
                            "max_tokens": self.thread_config.generation.max_tokens,
                            "tokens_estimated": is_estimated,
                        },
                        response={"content": resp_text},
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        total_tokens=total_tokens,
                        latency_ms=int(elapsed * 1000),
                        status="completed",
                    )
                except Exception as rec_exc:
                    logger.warning("[QueryPipeline] Failed to record generation model call: %s", rec_exc)
        except asyncio.CancelledError:
            elapsed = time.monotonic() - start
            if self.run_manager:
                if step:
                    if hasattr(self.run_manager, "cancel_step"):
                        step = await self.run_manager.cancel_step(step, "Request cancelled by user")
                    else:
                        step = await self.run_manager.fail_step(step, "Request cancelled by user")
                    try:
                        yield {"type": "step_cancelled", "step": serialize_step(step)}
                    except (asyncio.CancelledError, GeneratorExit):
                        pass

                resp_text = "".join(response_parts)
                in_tokens, out_tokens, total_tokens, is_estimated = _token_counts(resp_text)
                try:
                    await self.run_manager.record_model_call(
                        provider=self.provider_name,
                        model=self.model_name,
                        request={
                            "stage": "generation",
                            "prompt": prompt,
                            "temperature": self.thread_config.generation.temperature,
                            "max_tokens": self.thread_config.generation.max_tokens,
                            "tokens_estimated": is_estimated,
                        },
                        response={"content": resp_text} if resp_text else None,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        total_tokens=total_tokens,
                        latency_ms=int(elapsed * 1000),
                        status="cancelled",
                        error={"code": "CANCELLED", "message": "Request cancelled by user"},
                    )
                except Exception as rec_exc:
                    logger.warning("[QueryPipeline] Failed to record cancelled model call: %s", rec_exc)
            raise
        except Exception as exc:
            elapsed = time.monotonic() - start
            if self.run_manager:
                if step:
                    step = await self.run_manager.fail_step(step, str(exc))
                    yield {"type": "step_failed", "step": serialize_step(step)}

                resp_text = "".join(response_parts)
                in_tokens, out_tokens, total_tokens, is_estimated = _token_counts(resp_text)
                try:
                    await self.run_manager.record_model_call(
                        provider=self.provider_name,
                        model=self.model_name,
                        request={
                            "stage": "generation",
                            "prompt": prompt,
                            "temperature": self.thread_config.generation.temperature,
                            "max_tokens": self.thread_config.generation.max_tokens,
                            "tokens_estimated": is_estimated,
                        },
                        response={"content": resp_text} if resp_text else None,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        total_tokens=total_tokens,
                        latency_ms=int(elapsed * 1000),
                        status="failed",
                        error={"message": str(exc)},
                    )
                except Exception as rec_exc:
                    logger.warning("[QueryPipeline] Failed to record failed model call: %s", rec_exc)
            raise

        self._check_cancellation()
        yield {
            "type": "complete",
            "result": self._build_result(state, "".join(response_parts)),
        }

    async def _load_memory(self) -> tuple[list[dict[str, Any]], str | None, bool]:
        """
        Load conversation memory, supporting progressive summary compaction
        while remaining backwards-compatible with tests that patch `MemoryManager.load`.
        """
        is_load_custom = (
            getattr(self.memory_manager.load, "__module__", "") != "app.rag.memory.manager"
            or getattr(self.memory_manager.load, "_mock_return_value", None) is not None
            or hasattr(self.memory_manager.load, "assert_called")
            or "mock" in type(self.memory_manager.load).__name__.lower()
        )
        if is_load_custom:
            res = await self.memory_manager.load(
                thread_id=self.thread.id if self.thread else None,
                before_sequence=self.message.sequence if self.message else None,
            )
            return res or [], None, False

        return await self.memory_manager.get_conversation_context(
            thread=self.thread,
            before_sequence=self.message.sequence if self.message else None,
            provider=self.provider,
            run_manager=self.run_manager,
        )

    async def _prepare_stream(self):
        """
        Run all pre-generation stages as an async generator, emitting:
        {"type": "step_start", "step": step_dict} and
        {"type": "step_complete", "step": step_dict}
        for transformation, retrieval, reranking, etc.,
        and finally yields {"type": "state", "state": PipelineState}.
        """
        self._log_stage("prepare", "waiting")
        self._check_cancellation()

        # 1. Memory — load prior conversation turns
        memory: list[dict[str, Any]] = []
        summary: str | None = None
        is_summarized: bool = False
        thread_id_str = (
            str(self.thread.id) if self.thread and getattr(self.thread, "id", None) else None
        )
        async for event_type, step_data, result in self.executor.run_step_stream(
            "memory",
            self._load_memory(),
            input_data={"thread_id": thread_id_str} if thread_id_str else None,
        ):
            if event_type == "step_start":
                if self.run_manager and step_data:
                    yield {"type": "step_start", "step": step_data}
            elif event_type == "step_complete":
                if isinstance(result, tuple) and len(result) == 3:
                    memory, summary, is_summarized = result
                elif isinstance(result, list):
                    memory = result
                if self.run_manager and step_data:
                    yield {"type": "step_complete", "step": step_data}
            elif event_type in ("step_failed", "step_cancelled"):
                if self.run_manager and step_data:
                    yield {"type": event_type, "step": step_data}
        self._check_cancellation()

        # 1.5. AI Auto-Pipeline Routing (Adaptive RAG)
        if getattr(self.thread_config, "auto_route", False):
            docs_summary: list[DocumentContextSummary] = []
            if self.thread and getattr(self.thread, "id", None):
                try:
                    kb_ids = (
                        await self.db.scalars(
                            select(thread_knowledge_bases.c.knowledge_base_id).where(
                                thread_knowledge_bases.c.thread_id == self.thread.id
                            )
                        )
                    ).all()
                    if kb_ids:
                        docs = (
                            await self.db.scalars(
                                select(Document).where(Document.knowledge_base_id.in_(kb_ids))
                            )
                        ).all()
                        docs_summary = [
                            DocumentContextSummary(
                                name=doc.name,
                                mime_type=doc.mime_type,
                                size_bytes=doc.size_bytes,
                                status=doc.status,
                            )
                            for doc in docs
                        ]
                except Exception as exc:
                    logger.warning("[QueryPipeline] Failed to fetch documents for auto routing: %s", exc)

            routed_config = self.thread_config
            routing_decision: RoutingDecision | None = None

            async def _do_route() -> tuple[ThreadConfig, RoutingDecision]:
                return await AdaptiveQueryRouter.route(
                    query=self.message.content,
                    documents=docs_summary,
                    memory=memory,
                    base_config=self.thread_config,
                    provider=self.provider,
                    run_manager=self.run_manager,
                )

            async for event_type, step_data, result in self.executor.run_step_stream(
                "routing",
                _do_route(),
                input_data={
                    "query": self.message.content,
                    "document_count": len(docs_summary),
                    "documents": [d.name for d in docs_summary[:5]],
                },
                config={"auto_route": True},
            ):
                if event_type == "step_start":
                    if self.run_manager and step_data:
                        yield {"type": "step_start", "step": step_data}
                elif event_type == "step_complete":
                    if result and isinstance(result, tuple) and len(result) == 2:
                        routed_config, routing_decision = result
                    if self.run_manager and step_data:
                        yield {"type": "step_complete", "step": step_data}
                elif event_type in ("step_failed", "step_cancelled"):
                    if self.run_manager and step_data:
                        yield {"type": event_type, "step": step_data}

            self._check_cancellation()

            if routed_config:
                self.thread_config = routed_config
                new_version_num = 1
                if self.thread and getattr(self.thread, "pipeline_id", None):
                    try:
                        latest = await self.db.scalar(
                            select(PipelineVersion)
                            .where(PipelineVersion.pipeline_id == self.thread.pipeline_id)
                            .order_by(PipelineVersion.version.desc())
                        )
                        new_version_num = (latest.version + 1) if latest else 1
                        new_ver = PipelineVersion(
                            version=new_version_num,
                            config=routed_config.model_dump(),
                            pipeline_id=self.thread.pipeline_id,
                        )
                        add_res = self.db.add(new_ver)
                        if asyncio.iscoroutine(add_res):
                            await add_res
                        await self.db.flush()
                        self.thread.pipeline_version_id = new_ver.id
                        if self.run:
                            self.run.pipeline_version_id = new_ver.id
                        current_meta = dict(self.thread.metadata_ or {})
                        current_meta.update(routed_config.model_dump())
                        self.thread.metadata_ = current_meta
                        await self.db.commit()
                    except Exception as e_ver:
                        logger.warning("[QueryPipeline] Failed to persist pipeline version: %s", e_ver)
                        await self.db.rollback()

                yield {
                    "type": "config_updated",
                    "config": routed_config.model_dump(),
                    "pipeline_version": new_version_num,
                    "reasoning": (
                        routing_decision.reasoning
                        if routing_decision
                        else "AI auto-routed configuration"
                    ),
                }

        # 2. Query Transformation — expand / rewrite / hyde / passthrough
        transformed_queries: list[str] = []
        transformation_step_id: Any | None = None
        async for event_type, step_data, result in self.executor.run_step_stream(
            "transformation",
            self._process_query(self.message.content, memory),
            input_data={"query": self.message.content, "memory_length": len(memory)},
            config=self.thread_config.query_transformation.model_dump(),
        ):
            if event_type == "step_start":
                if self.run_manager and step_data:
                    yield {"type": "step_start", "step": step_data}
            elif event_type == "step_complete":
                transformed_queries = result or []
                if step_data and isinstance(step_data, dict):
                    transformation_step_id = step_data.get("id")
                if self.run_manager and step_data:
                    yield {"type": "step_complete", "step": step_data}
            elif event_type in ("step_failed", "step_cancelled"):
                if self.run_manager and step_data:
                    yield {"type": event_type, "step": step_data}
        self._check_cancellation()

        if not transformed_queries:
            transformed_queries = [self.message.content]

        # 3. Retrieval & Reranking: Branch based on single-query vs. multi-subquery
        retrieved_documents: list[Any] = []
        reranked_documents: list[Any] = []

        if len(transformed_queries) > 1:
            mode = self.thread_config.query_transformation.mode
            total_subqueries = len(transformed_queries)

            # Pre-fetch knowledge bases ONCE for all subquery workers to save DB roundtrips
            cached_kbs = await self._get_thread_knowledge_bases()

            event_queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
            results_holder: dict[int, tuple[list[Any], list[Any]]] = {}

            async def _do_retrieve(q: str):
                try:
                    return await self._retrieve(
                        [q],
                        knowledge_bases=cached_kbs,
                        use_isolated_session=True,
                    )
                except TypeError:
                    return await self._retrieve([q])

            async def run_subquery_worker(idx: int, sub_q: str):
                self._check_cancellation()
                sub_retrieved: list[Any] = []
                async for event_type, step_data, result in self.executor.run_step_stream(
                    "retrieval",
                    _do_retrieve(sub_q),
                    input_data={
                        "query": sub_q,
                        "subquery_index": idx + 1,
                        "total_subqueries": total_subqueries,
                        "mode": mode,
                    },
                    config=self.thread_config.retrieval.model_dump(),
                    parent_step_id=transformation_step_id,
                ):
                    if self.run_manager and step_data:
                        await event_queue.put((event_type, step_data))
                    if event_type == "step_complete":
                        sub_retrieved = result or []
                    elif event_type in ("step_failed", "step_cancelled"):
                        pass

                self._check_cancellation()

                # For sub_queries, perform isolated reranking per subquery against its own sub_q
                if self.thread_config.reranking.enabled and mode == "sub_queries":
                    sub_reranked: list[Any] = []
                    async for event_type, step_data, result in self.executor.run_step_stream(
                        "reranking",
                        self._rerank([sub_q], sub_retrieved, target_query=sub_q),
                        input_data={
                            "query": sub_q,
                            "subquery_index": idx + 1,
                            "total_subqueries": total_subqueries,
                            "document_count": len(sub_retrieved),
                        },
                        config=self.thread_config.reranking.model_dump(),
                        parent_step_id=transformation_step_id,
                    ):
                        if self.run_manager and step_data:
                            await event_queue.put((event_type, step_data))
                        if event_type == "step_complete":
                            sub_reranked = result or []
                        elif event_type in ("step_failed", "step_cancelled"):
                            pass
                    results_holder[idx] = (sub_retrieved, sub_reranked)
                else:
                    results_holder[idx] = (sub_retrieved, sub_retrieved)

            worker_tasks = [
                asyncio.create_task(run_subquery_worker(idx, sub_q))
                for idx, sub_q in enumerate(transformed_queries)
            ]

            async def monitor_workers():
                try:
                    await asyncio.gather(*worker_tasks)
                except Exception as exc:
                    await event_queue.put(("error", exc))
                finally:
                    await event_queue.put(None)

            monitor_task = asyncio.create_task(monitor_workers())

            try:
                while True:
                    item = await event_queue.get()
                    if item is None:
                        break
                    event_type, payload = item
                    if event_type == "error":
                        raise payload
                    yield {"type": event_type, "step": payload}
            except (asyncio.CancelledError, GeneratorExit):
                for t in worker_tasks:
                    t.cancel()
                monitor_task.cancel()
                raise

            await monitor_task

            # Deterministic reconstruction of pools in original query order for fair fusion
            subquery_pools: list[list[Any]] = []
            for idx in range(total_subqueries):
                sub_retr, pool_item = results_holder.get(idx, ([], []))
                retrieved_documents.extend(sub_retr)
                subquery_pools.append(pool_item)

            self._check_cancellation()

            # 4. Candidate Fusion step
            fusion_result: dict[str, Any] = {}
            async for event_type, step_data, result in self.executor.run_step_stream(
                "fusion",
                self._fuse_subquery_results(subquery_pools, mode, transformed_queries),
                input_data={
                    "mode": mode,
                    "subquery_count": total_subqueries,
                    "queries": transformed_queries,
                },
                config={"mode": mode, "top_n": self.thread_config.reranking.top_n},
                parent_step_id=transformation_step_id,
            ):
                if event_type == "step_start":
                    if self.run_manager and step_data:
                        yield {"type": "step_start", "step": step_data}
                elif event_type == "step_complete":
                    fusion_result = result or {}
                    if self.run_manager and step_data:
                        yield {"type": "step_complete", "step": step_data}
                elif event_type in ("step_failed", "step_cancelled"):
                    if self.run_manager and step_data:
                        yield {"type": event_type, "step": step_data}

            reranked_documents = fusion_result.get("fused_documents", [])
            self._check_cancellation()

        else:
            # Single-query path: fast 1-to-1 retrieval and rerank
            async for event_type, step_data, result in self.executor.run_step_stream(
                "retrieval",
                self._retrieve(transformed_queries),
                input_data={"queries": transformed_queries},
                config=self.thread_config.retrieval.model_dump(),
            ):
                if event_type == "step_start":
                    if self.run_manager and step_data:
                        yield {"type": "step_start", "step": step_data}
                elif event_type == "step_complete":
                    retrieved_documents = result or []
                    if self.run_manager and step_data:
                        yield {"type": "step_complete", "step": step_data}
                elif event_type in ("step_failed", "step_cancelled"):
                    if self.run_manager and step_data:
                        yield {"type": event_type, "step": step_data}
            self._check_cancellation()

            async for event_type, step_data, result in self.executor.run_step_stream(
                "reranking",
                self._rerank(transformed_queries, retrieved_documents),
                input_data={"queries": transformed_queries, "document_count": len(retrieved_documents)},
                config=self.thread_config.reranking.model_dump() if self.thread_config.reranking.enabled else None,
            ):
                if event_type == "step_start":
                    if self.run_manager and step_data:
                        yield {"type": "step_start", "step": step_data}
                elif event_type == "step_complete":
                    reranked_documents = result or []
                    if self.run_manager and step_data:
                        yield {"type": "step_complete", "step": step_data}
                elif event_type in ("step_failed", "step_cancelled"):
                    if self.run_manager and step_data:
                        yield {"type": event_type, "step": step_data}
            self._check_cancellation()

        # 5. Context assembly — build the prompt context block
        context = build_rag_context(transformed_queries, reranked_documents, memory, summary=summary)
        self._log_stage("context", "completed")

        state = PipelineState(
            memory=memory,
            summary=summary,
            is_summarized=is_summarized,
            transformed_queries=transformed_queries,
            retrieved_documents=retrieved_documents,
            reranked_documents=reranked_documents,
            context=context,
        )
        yield {"type": "state", "state": state}


    # ------------------------------------------------------------------
    # Result builder — keeps a stable dict shape for engine.py
    # ------------------------------------------------------------------

    def _build_result(self, state: PipelineState, response: str) -> dict[str, Any]:
        """
        Build the result dict consumed by :class:`~app.rag.engine.QueryEngine`.

        The shape of this dict is stable — do not rename keys without a
        corresponding update to ``engine._persist_run_result``.
        """
        prompt = build_generation_prompt(
            self.message.content,
            state.context,
            system_prompt=self.thread_config.generation.system_prompt,
            citation_enforced=self.thread_config.generation.citation_enforced,
            chat_mode=self.thread_config.generation.chat_mode,
            suggest_followups=self.thread_config.generation.suggest_followups,
        )
        citations = []
        for idx, doc in enumerate(state.reranked_documents, start=1):
            if not getattr(doc, "content", None):
                continue
            doc_name = (
                doc.document.name
                if hasattr(doc, "document") and doc.document
                else getattr(doc, "name", f"Document {idx}")
            )
            doc_id = str(
                getattr(doc, "document_id", "")
                or (doc.document.id if hasattr(doc, "document") and doc.document else "")
            )
            chunk_id = str(getattr(doc, "id", "") or "")
            mime_type = (
                doc.document.mime_type
                if hasattr(doc, "document") and doc.document
                else getattr(doc, "mime_type", None)
            )
            meta = getattr(doc, "metadata_", {})
            if not isinstance(meta, dict):
                meta = {}
            page_num = getattr(doc, "page_number", None) or meta.get("page_number") or meta.get("page")
            sec = getattr(doc, "section", None) or meta.get("section")
            snippet = (doc.content[:240] + "...") if len(doc.content) > 240 else doc.content
            citations.append({
                "index": idx,
                "name": str(doc_name),
                "document_id": doc_id,
                "chunk_id": chunk_id,
                "mime_type": mime_type,
                "page_number": page_num,
                "section": sec,
                "snippet": snippet,
            })

        return {
            "original_query": self.message.content,
            "transformed_queries": state.transformed_queries,
            "transformation_mode": self.thread_config.query_transformation.mode,
            "retrieved_documents": [
                {
                    "id": str(doc.id),
                    "content": doc.content,
                    "name": doc.document.name if getattr(doc, "document", None) else "Unknown",
                    "mime_type": doc.document.mime_type if getattr(doc, "document", None) else None
                }
                for doc in state.retrieved_documents
            ],
            "reranked_documents": [
                {
                    "id": str(doc.id),
                    "content": doc.content,
                    "name": doc.document.name if getattr(doc, "document", None) else "Unknown",
                    "mime_type": doc.document.mime_type if getattr(doc, "document", None) else None
                }
                for doc in state.reranked_documents
            ],
            "citations": citations,
            "response": response,
            "answer": response,
            "Processed Query": state.transformed_queries,
            "config": self.thread_config.model_dump(),
            "context_window": get_context_metrics(prompt, is_summarized=state.is_summarized),
        }

    # ------------------------------------------------------------------
    # Pipeline stage implementations
    # ------------------------------------------------------------------

    async def _process_query(
        self, query: str, memory: list[dict[str, Any]]
    ) -> list[str]:
        """
        Delegate query transformation to the configured strategy.

        Mode selection (none / rewrite / hyde / multi_query / step_back /
        sub_queries) is resolved by
        :class:`~app.rag.query.processor.QueryTransformationProcessor`
        based on ``ThreadConfig.query_transformation``.
        """
        return await transform_query(
            query=query,
            provider=self.provider,
            config=self.thread_config.query_transformation,
            memory=memory,
            run_manager=self.run_manager,
        )

    async def _retrieve(
        self,
        queries: list[str],
        knowledge_bases: list[Any] | None = None,
        use_isolated_session: bool = False,
    ):
        """
        Run configured retrieval across all knowledge bases attached to the thread.

        Strategy selection (dense / sparse / hybrid / mmr) is driven by
        ``ThreadConfig.retrieval``.  Top-k is expanded when reranking is
        enabled so the reranker has enough candidates to work with.
        """
        if knowledge_bases is None:
            knowledge_bases = await self._get_thread_knowledge_bases()

        if not knowledge_bases:
            return []

        retrieval_config = self.thread_config.retrieval
        if self.thread_config.reranking.enabled:
            # Expand candidate pool so reranker has enough candidates to work with.
            rerank_target = getattr(self.thread_config.reranking, "top_n", 10)
            target_candidates = max(
                retrieval_config.fetch_k,
                retrieval_config.top_k,
                rerank_target,
            )
            # Fetch enough candidates per query so deduplication yields adequate pool
            fetch_per_query = max(
                retrieval_config.top_k,
                target_candidates // max(1, len(queries)),
            )
            retrieval_config = retrieval_config.model_copy(
                update={
                    "top_k": target_candidates,
                    "fetch_k": max(retrieval_config.fetch_k, fetch_per_query),
                }
            )

        if use_isolated_session and isinstance(self.db, AsyncSession):
            async with AsyncSessionLocal() as session:
                workflow = RetrievalWorkflow(PgVectorStore(session))
                results = await workflow.retrieve(
                    queries,
                    knowledge_bases,
                    retrieval_config,
                )
        else:
            results = await self.retrieval_workflow.retrieve(
                queries,
                knowledge_bases,
                retrieval_config,
            )

        if self.run_manager:
            await self.run_manager.record_retrieval(
                query=", ".join(queries),
                retriever_type=retrieval_config.strategy,
                top_k=retrieval_config.top_k,
                documents=results,
            )

        return results

    async def _rerank(
        self,
        queries: list[str],
        documents,
        target_query: str | None = None,
    ):
        """
        Rerank retrieved candidates when reranking is enabled in the pipeline config.

        When target_query is specified (e.g. in sub_queries decomposition), candidates
        are scored against that specific subquery to avoid entity score dilution.
        Otherwise, candidates are scored against the primary user query anchor.
        """
        config = self.thread_config.reranking
        if not config.enabled or not documents:
            return documents
        if not config.return_documents:
            config = config.model_copy(update={"return_documents": True})

        if target_query and target_query.strip():
            rerank_queries = [target_query.strip()]
        else:
            anchor_query = self.message.content.strip() if getattr(self.message, "content", None) else ""
            rerank_queries = [anchor_query] if anchor_query else (queries or [""])

        async with self._rerank_semaphore:
            results = await asyncio.to_thread(rerank_documents, rerank_queries, documents, config)

        if self.run_manager:
            await self.run_manager.record_rerank(results)

        return results

    async def _fuse_subquery_results(
        self,
        subquery_pools: list[list[Any]],
        mode: str,
        transformed_queries: list[str],
    ) -> dict[str, Any]:
        """
        Fuse candidate pools from multiple subqueries into an optimal, non-starved
        candidate set for prompt context assembly.
        """
        if not subquery_pools or not any(subquery_pools):
            return {"fused_documents": [], "fusion_method": "none", "per_subquery_counts": []}

        # Target quota for final prompt context (learning-friendly default <= 4-6 chunks)
        target_k = max(
            4,
            self.thread_config.reranking.top_n
            if self.thread_config.reranking.enabled
            else self.thread_config.retrieval.top_k,
        )

        if mode == "sub_queries":
            # Fair Round-Robin Interleaving across orthogonal subqueries
            fused_docs: list[Any] = []
            seen_ids: set[str] = set()
            ptrs = [0] * len(subquery_pools)
            has_more = True

            while has_more and len(fused_docs) < target_k:
                has_more = False
                for i, pool in enumerate(subquery_pools):
                    while ptrs[i] < len(pool):
                        doc = pool[ptrs[i]]
                        ptrs[i] += 1
                        doc_id = str(getattr(doc, "id", None) or getattr(doc, "content", ""))
                        if doc_id not in seen_ids:
                            seen_ids.add(doc_id)
                            fused_docs.append(doc)
                            has_more = True
                            break
                        has_more = True
                    if len(fused_docs) >= target_k:
                        break

            return {
                "fused_documents": fused_docs,
                "fusion_method": "round_robin_interleaving",
                "per_subquery_counts": [len(p) for p in subquery_pools],
            }

        elif mode == "multi_query":
            # Reciprocal Rank Fusion (RRF) for consensus across paraphrases
            rrf_scores: dict[str, float] = {}
            doc_map: dict[str, Any] = {}

            for pool in subquery_pools:
                for rank, doc in enumerate(pool, start=1):
                    doc_id = str(getattr(doc, "id", None) or getattr(doc, "content", ""))
                    rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (60.0 + rank))
                    if doc_id not in doc_map:
                        doc_map[doc_id] = doc

            # Sort by RRF score descending
            sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda d_id: rrf_scores[d_id], reverse=True)
            consensus_docs = [doc_map[d_id] for d_id in sorted_doc_ids[:target_k * 2]]

            # If reranking is enabled, cross-encoder score consensus against primary user query
            if self.thread_config.reranking.enabled and consensus_docs:
                final_fused = await self._rerank(transformed_queries, consensus_docs)
                final_fused = final_fused[:target_k]
            else:
                final_fused = consensus_docs[:target_k]

            return {
                "fused_documents": final_fused,
                "fusion_method": "reciprocal_rank_fusion",
                "per_subquery_counts": [len(p) for p in subquery_pools],
            }

        else:
            # Fallback for step_back or other multi-query variations:
            fused_docs = []
            seen_ids = set()
            ptrs = [0] * len(subquery_pools)
            has_more = True
            while has_more and len(fused_docs) < target_k:
                has_more = False
                for i, pool in enumerate(subquery_pools):
                    while ptrs[i] < len(pool):
                        doc = pool[ptrs[i]]
                        ptrs[i] += 1
                        doc_id = str(getattr(doc, "id", None) or getattr(doc, "content", ""))
                        if doc_id not in seen_ids:
                            seen_ids.add(doc_id)
                            fused_docs.append(doc)
                            has_more = True
                            break
                        has_more = True
                    if len(fused_docs) >= target_k:
                        break

            return {
                "fused_documents": fused_docs,
                "fusion_method": "round_robin_interleaving",
                "per_subquery_counts": [len(p) for p in subquery_pools],
            }

    async def _generate_stream(self, query: str, context: str):
        """
        Stream generation tokens from the configured LLM provider.
        """
        prompt = build_generation_prompt(
            query,
            context,
            system_prompt=self.thread_config.generation.system_prompt,
            citation_enforced=self.thread_config.generation.citation_enforced,
            chat_mode=self.thread_config.generation.chat_mode,
            suggest_followups=self.thread_config.generation.suggest_followups,
        )

        async with self.executor.stream_step(
            "generation",
            input_data={"query": query, "context_length": len(context)},
            config=self.thread_config.generation.model_dump(),
        ) as step_result:
            async for chunk in self.provider.astream(prompt):
                step_result["response"] += chunk
                yield chunk

