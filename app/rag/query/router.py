"""
Adaptive Query Router for AI Auto-Pipeline Configuration.

Inspects attached files (names, sizes, types), conversation history,
and user query intent to dynamically generate optimal pipeline configurations.
Uses a fast, lightweight LLM (Groq 20B or Gemini Flash-Lite) with an instant
deterministic heuristic safety net.
"""
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.rag.generation.base import BaseGenerationProvider
from app.rag.query.base import execute_prompt_chain
from app.schemas.thread import GenerationConfig, ThreadConfig

logger = logging.getLogger(__name__)

_SINGLE_QUERY_MODES = frozenset({"none", "rewrite", "step_back"})


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        return max(low, min(int(value), high))
    except (TypeError, ValueError):
        return default


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    try:
        return max(low, min(float(value), high))
    except (TypeError, ValueError):
        return default


@dataclass
class DocumentContextSummary:
    name: str
    mime_type: str | None = None
    size_bytes: int | None = None
    status: str = "completed"

    def to_summary_str(self) -> str:
        size_str = ""
        if self.size_bytes is not None:
            if self.size_bytes < 1024:
                size_str = f", {self.size_bytes} B"
            elif self.size_bytes < 1024 * 1024:
                size_str = f", {self.size_bytes / 1024:.1f} KB"
            else:
                size_str = f", {self.size_bytes / (1024 * 1024):.1f} MB"
        m_type = f" ({self.mime_type})" if self.mime_type else ""
        return f"- {self.name}{m_type}{size_str}"


class RoutingDecision(BaseModel):
    reasoning: str = Field(description="Explanation of why this pipeline configuration was selected")
    query_transformation_mode: Literal[
        "none", "rewrite", "hyde", "multi_query", "step_back", "sub_queries"
    ] = "none"
    query_count: int = 1
    include_original: bool = True
    retrieval_strategy: Literal["hybrid", "dense", "sparse", "mmr"] = "hybrid"
    top_k: int = 6
    fetch_k: int = 16
    alpha: float = 0.5
    mmr_lambda: float = 0.5
    reranking_enabled: bool = True
    rerank_top_n: int = 4
    temperature: float = 0.2


ROUTER_PROMPT = """You are an expert RAG (Retrieval-Augmented Generation) pipeline router.
Your job is to analyze the user's question, conversation history, and uploaded files to determine the single best pipeline configuration for optimal accuracy and latency.

Uploaded Files:
{files_info}

Conversation History:
{history_info}

User Question:
{query}

Guidance:
1. query_transformation_mode:
   - "none": Direct factual question, simple lookup, or conversational greeting.
   - "rewrite": Follow-up question containing ambiguous pronouns referencing previous history.
   - "sub_queries": Comparative question ("vs", "compare", "differences") or multi-part question.
   - "step_back": Foundational, abstract, or conceptual inquiry ("why does", "principles of").
   - "hyde": Domain-specific technical questions where hypothetical passages bridge semantic distance.
   - "multi_query": Questions with alternative phrasings or vocabulary mismatch.
2. query_count (integer 1-6):
   - 1 for "none", "rewrite", or "step_back".
   - 2-3 for "hyde" or focused "multi_query".
   - 3-5 for multi-part "sub_queries" or broad "multi_query".
3. include_original (boolean):
   - true for "multi_query", "hyde", "step_back", or "none".
   - false for "rewrite" (when resolving pronouns) or "sub_queries" (when fully decomposing).
4. retrieval_strategy:
   - "hybrid": Best general-purpose balance of keyword and dense vector search.
   - "sparse": Exact term matching, code symbols, error codes, specific numbers, or tabular CSV lookup.
   - "dense": Purely conceptual or semantic questions without rare proper nouns.
   - "mmr": Exploratory queries where diversity is critical.
5. top_k (integer 2-20) & fetch_k (integer >= top_k, up to 50):
   - Simple lookup: top_k 4-6, fetch_k 10-16.
   - Comparative, multi-part, or exploratory: top_k 8-15, fetch_k 20-36.
6. alpha (float 0.0-1.0): 0.1-0.3 for keyword-heavy/code; 0.5 for balanced; 0.7-0.9 for semantic.
7. mmr_lambda (float 0.0-1.0): 0.3-0.5 for high diversity when strategy is "mmr"; 0.5-0.7 otherwise.
8. reranking_enabled (boolean) & rerank_top_n (integer 2-10, <= top_k):
   - true for high accuracy (rerank_top_n 3-4 for simple, 5-8 for comparative/synthesis); false for trivial greetings.
9. temperature (float 0.0-1.0):
   - 0.0-0.2 for strict factual, code, or tabular queries.
   - 0.3-0.5 for conceptual explanations or synthesis.
   - 0.6-0.8 for open-ended brainstorming or creative drafting.

Return ONLY a valid JSON object matching this schema:
{{
  "reasoning": "1-2 sentence explanation of why these settings were selected",
  "query_transformation_mode": "none|rewrite|hyde|multi_query|step_back|sub_queries",
  "query_count": 1,
  "include_original": true,
  "retrieval_strategy": "hybrid|dense|sparse|mmr",
  "top_k": 6,
  "fetch_k": 16,
  "alpha": 0.5,
  "mmr_lambda": 0.5,
  "reranking_enabled": true,
  "rerank_top_n": 4,
  "temperature": 0.2
}}"""


class AdaptiveQueryRouter:
    """
    Evaluates query + file context to dynamically configure the RAG pipeline.
    """

    @classmethod
    def resolve_router_provider(
        cls, fallback_provider: BaseGenerationProvider | None = None
    ) -> BaseGenerationProvider | None:
        """
        Resolves the dedicated lightweight router model:
        Prefers Groq 20B (ultra-fast LPUs, ~150ms latency), then Gemini Flash-Lite.
        Falls back to the current active generation provider.
        """
        try:
            from app.rag.generation.factory import provider_model_factory

            if os.getenv("GROQ_API_KEY"):
                config = GenerationConfig(
                    provider="groq",
                    llm_model="openai/gpt-oss-20b",
                    temperature=0.1,
                    max_tokens=384,
                )
                return provider_model_factory.registry.get("groq", config)

            if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
                config = GenerationConfig(
                    provider="gemini",
                    llm_model="gemini-3.5-flash-lite",
                    temperature=0.1,
                    max_tokens=384,
                )
                return provider_model_factory.registry.get("gemini", config)
        except Exception as exc:
            logger.warning("[AdaptiveQueryRouter] Could not resolve dedicated router model: %s", exc)

        return fallback_provider

    @classmethod
    def classify_heuristically(
        cls,
        query: str,
        documents: list[DocumentContextSummary] | None = None,
        memory: list[dict[str, Any]] | None = None,
    ) -> RoutingDecision:
        """
        Instant deterministic rule-based classifier (sub-millisecond latency).
        Acts as the primary fast-path or safety net.
        """
        stripped = query.strip()
        lower = stripped.lower()
        has_memory = bool(memory and len(memory) > 0)
        docs = documents or []

        # 1. Greetings / Conversational chitchat
        greeting_pattern = r"^(\s*(hi|hello|hey|howdy|good\s+(morning|afternoon|evening)|who\s+are\s+you|what\s+can\s+you\s+do))\b"
        if re.search(greeting_pattern, lower) and len(stripped.split()) <= 6:
            return RoutingDecision(
                reasoning="Query is a conversational greeting/chitchat; bypassed heavy retrieval and transformation.",
                query_transformation_mode="none",
                query_count=1,
                include_original=True,
                retrieval_strategy="hybrid",
                top_k=2,
                fetch_k=4,
                alpha=0.5,
                mmr_lambda=0.5,
                reranking_enabled=False,
                rerank_top_n=2,
                temperature=0.4,
            )

        # File characteristics
        has_csv = any(d.name.endswith((".csv", ".tsv", ".xlsx")) or (d.mime_type and "csv" in d.mime_type) for d in docs)
        has_code = any(d.name.endswith((".py", ".js", ".ts", ".json", ".sql", ".sh")) for d in docs)

        # 2. Comparative / Multi-part queries
        comparison_pattern = r"\b(vs|versus|compare|differences?\s+between|pros\s+and\s+cons|both\s+|and\s+also)\b"
        if re.search(comparison_pattern, lower):
            return RoutingDecision(
                reasoning="Comparative multi-topic question detected; selected sub-query decomposition with hybrid retrieval and reranking.",
                query_transformation_mode="sub_queries",
                query_count=3,
                include_original=False,
                retrieval_strategy="hybrid",
                top_k=10,
                fetch_k=24,
                alpha=0.5,
                mmr_lambda=0.5,
                reranking_enabled=True,
                rerank_top_n=6,
                temperature=0.2,
            )

        # 3. High-level / Conceptual / Foundational queries
        step_back_pattern = r"\b(why\s+does|how\s+does\s+.*\s+work|what\s+is\s+the\s+concept|principles?\s+of|theory\s+behind|overview\s+of)\b"
        if re.search(step_back_pattern, lower):
            return RoutingDecision(
                reasoning="Conceptual inquiry detected; selected step-back query expansion to retrieve foundational principles.",
                query_transformation_mode="step_back",
                query_count=1,
                include_original=True,
                retrieval_strategy="dense",
                top_k=6,
                fetch_k=16,
                alpha=0.7,
                mmr_lambda=0.6,
                reranking_enabled=True,
                rerank_top_n=4,
                temperature=0.3,
            )

        # 4. Code symbols, error traces, or exact tabular keywords
        code_symbol_pattern = r"(`[^`]+`|\b(error|exception|traceback|syntaxerror|nullpointer|status_code|4\d\d|5\d\d)\b|[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+)"
        if re.search(code_symbol_pattern, lower) or (has_csv and any(w in lower for w in ("row", "column", "count", "filter", "sum", "average", "where"))):
            return RoutingDecision(
                reasoning="Exact term, code symbol, or tabular data query detected; selected keyword-heavy sparse/BM25 retrieval.",
                query_transformation_mode="none",
                query_count=1,
                include_original=True,
                retrieval_strategy="sparse" if (has_csv or has_code) else "hybrid",
                top_k=6,
                fetch_k=12,
                alpha=0.2,
                mmr_lambda=0.5,
                reranking_enabled=True,
                rerank_top_n=4,
                temperature=0.1,
            )

        # 5. Pronoun ambiguity with conversational history
        pronoun_pattern = r"\b(it|they|that|this|those|these|he|she|him|her)\b"
        if has_memory and re.search(pronoun_pattern, lower):
            return RoutingDecision(
                reasoning="Conversational pronoun reference detected; selected query rewrite using chat history to resolve ambiguity.",
                query_transformation_mode="rewrite",
                query_count=1,
                include_original=False,
                retrieval_strategy="hybrid",
                top_k=6,
                fetch_k=16,
                alpha=0.5,
                mmr_lambda=0.5,
                reranking_enabled=True,
                rerank_top_n=4,
                temperature=0.2,
            )

        # 6. Default standard question
        return RoutingDecision(
            reasoning=f"Analyzed {len(docs)} document(s) and query intent; selected balanced hybrid retrieval with candidate reranking.",
            query_transformation_mode="rewrite" if has_memory else "none",
            query_count=1,
            include_original=not has_memory,
            retrieval_strategy="hybrid",
            top_k=6,
            fetch_k=16,
            alpha=0.5,
            mmr_lambda=0.5,
            reranking_enabled=True,
            rerank_top_n=4,
            temperature=0.2,
        )

    @classmethod
    async def route(
        cls,
        query: str,
        documents: list[DocumentContextSummary] | None = None,
        memory: list[dict[str, Any]] | None = None,
        base_config: ThreadConfig | None = None,
        provider: BaseGenerationProvider | None = None,
        run_manager: Any = None,
    ) -> tuple[ThreadConfig, RoutingDecision]:
        """
        Dynamically analyzes context and determines the optimal ThreadConfig.
        """
        base = base_config or ThreadConfig()
        docs = documents or []
        mem = memory or []

        # Instant check for greetings (no LLM overhead needed)
        lower = query.strip().lower()
        if re.search(r"^(\s*(hi|hello|hey|howdy|good\s+(morning|afternoon|evening)))\b", lower) and len(lower.split()) <= 4:
            decision = cls.classify_heuristically(query, docs, mem)
            return cls._apply_decision(base, decision), decision

        # Attempt fast LLM routing
        router_provider = cls.resolve_router_provider(fallback_provider=provider)
        decision: RoutingDecision | None = None

        if router_provider is not None:
            try:
                files_info = (
                    "\n".join(d.to_summary_str() for d in docs)
                    if docs
                    else "None (no attached documents; purely conversational or general knowledge)."
                )
                history_info = (
                    "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in mem[-4:])
                    if mem
                    else "None (start of conversation)."
                )

                prompt_text = ROUTER_PROMPT.format(
                    files_info=files_info,
                    history_info=history_info,
                    query=query.strip(),
                )

                from langchain_core.prompts import PromptTemplate

                prompt_obj = PromptTemplate.from_template("{raw_prompt}")
                raw_output = await execute_prompt_chain(
                    prompt=prompt_obj,
                    inputs={"raw_prompt": prompt_text},
                    provider=router_provider,
                    run_manager=run_manager,
                    stage_info={"stage": "routing", "transformer": "adaptive_router"},
                )

                # Parse JSON output from model
                decision = cls._parse_llm_json(raw_output)
            except Exception as exc:
                logger.warning("[AdaptiveQueryRouter] LLM routing failed, falling back to heuristics: %s", exc)

        if decision is None:
            decision = cls.classify_heuristically(query, docs, mem)

        new_config = cls._apply_decision(base, decision)
        return new_config, decision

    @classmethod
    def _parse_llm_json(cls, raw_output: str) -> RoutingDecision | None:
        """Parses and clamps model response into RoutingDecision."""
        if not raw_output or not raw_output.strip():
            return None

        text = raw_output.strip()
        # Strip markdown fences if present
        if "```" in text:
            match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
            if match:
                text = match.group(1)
            else:
                text = text.strip("`")

        try:
            data = json.loads(text)
            mode = data.get("query_transformation_mode", "none")
            query_count = 1 if mode in _SINGLE_QUERY_MODES else _clamp_int(data.get("query_count"), 1, 10, 2)
            top_k = _clamp_int(data.get("top_k"), 1, 100, 6)
            reranking_enabled = bool(data.get("reranking_enabled", True))
            default_fetch_k = min(200, max(top_k * 2, 12)) if reranking_enabled else top_k
            fetch_k = max(top_k, _clamp_int(data.get("fetch_k"), 1, 200, default_fetch_k))
            rerank_top_n = min(top_k, _clamp_int(data.get("rerank_top_n"), 1, 100, min(top_k, 4)))

            return RoutingDecision(
                reasoning=str(data.get("reasoning", "AI selected optimal configuration.")),
                query_transformation_mode=mode,
                query_count=query_count,
                include_original=bool(data.get("include_original", True)),
                retrieval_strategy=data.get("retrieval_strategy", "hybrid"),
                top_k=top_k,
                fetch_k=fetch_k,
                alpha=_clamp_float(data.get("alpha"), 0.0, 1.0, 0.5),
                mmr_lambda=_clamp_float(data.get("mmr_lambda"), 0.0, 1.0, 0.5),
                reranking_enabled=reranking_enabled,
                rerank_top_n=rerank_top_n,
                temperature=_clamp_float(data.get("temperature"), 0.0, 2.0, 0.2),
            )
        except Exception:
            return None

    @classmethod
    def _apply_decision(cls, base: ThreadConfig, decision: RoutingDecision) -> ThreadConfig:
        """Merges RoutingDecision into base ThreadConfig while preserving user's model/provider."""
        return base.model_copy(
            update={
                "auto_route": True,
                "query_transformation": base.query_transformation.model_copy(
                    update={
                        "mode": decision.query_transformation_mode,
                        "query_count": decision.query_count,
                        "include_original": decision.include_original,
                    }
                ),
                "retrieval": base.retrieval.model_copy(
                    update={
                        "strategy": decision.retrieval_strategy,
                        "top_k": decision.top_k,
                        "fetch_k": decision.fetch_k,
                        "alpha": decision.alpha,
                        "mmr_lambda": decision.mmr_lambda,
                    }
                ),
                "reranking": base.reranking.model_copy(
                    update={
                        "enabled": decision.reranking_enabled,
                        "top_n": decision.rerank_top_n,
                        "top_k": decision.rerank_top_n,
                    }
                ),
                "generation": base.generation.model_copy(
                    update={
                        "temperature": decision.temperature,
                    }
                ),
            }
        )
