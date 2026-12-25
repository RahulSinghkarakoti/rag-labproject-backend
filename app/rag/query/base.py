import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from app.rag.generation.base import BaseGenerationProvider
from app.schemas.thread import QueryTransformationConfig

logger = logging.getLogger(__name__)


def clean_queries(raw_text: str, max_count: int = 5, fallback_query: str = "") -> list[str]:
    """
    Cleans raw LLM response text into a list of clean, distinct search queries.
    Strips numbering, bullets, quotes, and conversational preamble.
    """
    if not raw_text or not raw_text.strip():
        return [fallback_query.strip()] if fallback_query.strip() else []

    lines = raw_text.strip().splitlines()
    cleaned: list[str] = []

    # Patterns to ignore conversational boilerplate lines
    ignore_prefixes = (
        "here are",
        "here is",
        "sure,",
        "certainly",
        "rewritten query:",
        "alternative queries:",
        "hypothetical passage:",
        "hypothetical document:",
        "step-back query:",
        "sub-queries:",
    )

    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue

        lower = line_str.lower()
        if any(lower.startswith(prefix) for prefix in ignore_prefixes) and (
            line_str.endswith(":") or len(line_str.split()) < 6
        ):
            continue

        # Strip list markers like "1. ", "1) ", "- ", "* ", "(1) "
        stripped = re.sub(r"^(\(?\d+[\.\)]|\*|-|\+)\s*", "", line_str)
        # Strip surrounding markdown quotes or backticks
        stripped = stripped.strip(" `\"'")

        if stripped and len(stripped) > 2:
            cleaned.append(stripped)

    # Deduplicate while preserving order
    deduped = list(dict.fromkeys(cleaned))

    if not deduped and fallback_query.strip():
        deduped = [fallback_query.strip()]

    return deduped[:max_count]


class BaseQueryTransformer(ABC):
    """Abstract base class for all query transformation techniques."""

    @abstractmethod
    async def transform(
        self,
        query: str,
        provider: BaseGenerationProvider,
        config: QueryTransformationConfig,
        memory: Any = None,
        run_manager: Any = None,
    ) -> list[str]:
        """
        Transforms the input query into one or more retrieval query strings.
        """
        raise NotImplementedError


async def execute_prompt_chain(
    prompt: Any,
    inputs: dict[str, Any],
    provider: BaseGenerationProvider,
    run_manager: Any = None,
    stage_info: dict[str, Any] | None = None,
) -> str:
    """
    Executes a prompt using a LangChain LCEL chain (prompt | model | StrOutputParser)
    when the provider exposes a LangChain BaseChatModel, or falls back to provider.ainvoke.
    Records model telemetry to run_manager if provided.
    """
    import time

    from app.rag.memory.context import estimate_context_tokens

    formatted = prompt.format(**inputs) if hasattr(prompt, "format") else str(prompt)
    start = time.monotonic()
    raw_response = None
    usage: dict[str, int] | None = None
    error = None

    try:
        model = getattr(provider, "model", None)
        from langchain_core.runnables import Runnable
        if model is not None and isinstance(model, Runnable) and hasattr(model, "ainvoke"):
            try:
                chain = prompt | model
                ai_message = await chain.ainvoke(inputs)
                usage = BaseGenerationProvider.extract_usage(ai_message)
                raw_content = getattr(ai_message, "content", ai_message)
                raw_response = BaseGenerationProvider._extract_text_content(raw_content)
            except Exception:
                if hasattr(provider, "ainvoke_with_usage"):
                    raw_response, usage = await provider.ainvoke_with_usage(formatted)
                else:
                    raw_response = await provider.ainvoke_safe(formatted)
        elif hasattr(provider, "ainvoke_with_usage"):
            raw_response, usage = await provider.ainvoke_with_usage(formatted)
        else:
            raw_response = await provider.ainvoke(formatted)

        import inspect
        if inspect.isawaitable(raw_response):
            raw_response = await raw_response
        return raw_response
    except Exception as exc:
        error = exc
        raise
    finally:
        if run_manager and hasattr(run_manager, "record_model_call"):
            elapsed_ms = int((time.monotonic() - start) * 1000)
            is_estimated = usage is None
            in_tokens = usage["input_tokens"] if usage else estimate_context_tokens(formatted)
            out_tokens = (
                usage["output_tokens"]
                if usage
                else (estimate_context_tokens(raw_response or "") if raw_response else 0)
            )
            total_tokens = usage["total_tokens"] if usage else (in_tokens + out_tokens)
            provider_name = getattr(provider, "provider_name", "unknown")
            config = getattr(provider, "config", None)
            model_name = (
                getattr(config, "model", None) or getattr(config, "llm_model", "unknown")
                if config
                else "unknown"
            )
            req_data = {
                "stage": "query_transformation",
                "prompt": formatted,
                "inputs": inputs,
                "tokens_estimated": is_estimated,
                **(stage_info or {}),
            }
            try:
                if error:
                    await run_manager.record_model_call(
                        provider=provider_name,
                        model=model_name,
                        request=req_data,
                        response={"content": raw_response} if raw_response else None,
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        total_tokens=total_tokens,
                        latency_ms=elapsed_ms,
                        status="failed",
                        error={"message": str(error)},
                    )
                else:
                    await run_manager.record_model_call(
                        provider=provider_name,
                        model=model_name,
                        request=req_data,
                        response={"content": raw_response},
                        input_tokens=in_tokens,
                        output_tokens=out_tokens,
                        total_tokens=total_tokens,
                        latency_ms=elapsed_ms,
                        status="completed",
                    )
            except Exception as rec_exc:
                logger.warning("[execute_prompt_chain] Failed to record model call: %s", rec_exc)

