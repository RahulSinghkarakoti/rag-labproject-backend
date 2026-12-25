from abc import ABC, abstractmethod
from typing import Any


class BaseGenerationProvider(ABC):
    """Shared provider interface used by every RAG pipeline stage."""

    provider_name: str = "base"

    def __init__(self, config: Any):
        self.config = config
        self.model = self._build_model(config)

    @abstractmethod
    def _build_model(self, config: Any):
        raise NotImplementedError

    @abstractmethod
    async def ainvoke(self, prompt: str) -> str:
        raise NotImplementedError

    @classmethod
    def _extract_text_content(cls, content: Any) -> str:
        """Extract clean text string from strings, lists, or structured dict blocks."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text_val = item.get("text")
                    if text_val and isinstance(text_val, str):
                        parts.append(text_val)
                elif hasattr(item, "text"):
                    text_val = getattr(item, "text", "")
                    if text_val and isinstance(text_val, str):
                        parts.append(text_val)
            return "".join(parts)
        if isinstance(content, dict):
            text_val = content.get("text")
            if text_val and isinstance(text_val, str):
                return text_val
        return str(content)

    @classmethod
    def extract_usage(cls, response: Any) -> dict[str, int] | None:
        """Extract token usage counts from a LangChain AIMessage or chunk."""
        if response is None:
            return None

        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict):
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")
            tot_tok = usage.get("total_tokens")
            if in_tok is not None or out_tok is not None:
                in_val = int(in_tok or 0)
                out_val = int(out_tok or 0)
                tot_val = int(tot_tok) if tot_tok is not None else in_val + out_val
                return {
                    "input_tokens": in_val,
                    "output_tokens": out_val,
                    "total_tokens": tot_val,
                }

        resp_meta = getattr(response, "response_metadata", None)
        if isinstance(resp_meta, dict):
            token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
            if isinstance(token_usage, dict):
                in_tok = token_usage.get("prompt_tokens", token_usage.get("input_tokens"))
                out_tok = token_usage.get("completion_tokens", token_usage.get("output_tokens"))
                tot_tok = token_usage.get("total_tokens")
                if in_tok is not None or out_tok is not None:
                    in_val = int(in_tok or 0)
                    out_val = int(out_tok or 0)
                    tot_val = int(tot_tok) if tot_tok is not None else in_val + out_val
                    return {
                        "input_tokens": in_val,
                        "output_tokens": out_val,
                        "total_tokens": tot_val,
                    }
        return None

    async def astream_with_usage(
        self,
        prompt: str,
        usage_out: dict[str, int] | None = None,
    ):
        """Yield text chunks while populating *usage_out* with provider token counts."""
        try:
            model = getattr(self, "model", None)
            if model is None or not hasattr(model, "astream"):
                text, usage = await self.ainvoke_with_usage(prompt)
                if usage_out is not None and usage:
                    usage_out.update(usage)
                yield text
                return

            async for chunk in model.astream(prompt):
                chunk_usage = self.extract_usage(chunk)
                if usage_out is not None and chunk_usage:
                    usage_out.update(chunk_usage)
                raw_content = getattr(chunk, "content", chunk)
                text = self._extract_text_content(raw_content)
                if text:
                    yield text
        except Exception as exc:
            from app.core.exceptions import AppException, sanitize_model_error
            if isinstance(exc, AppException):
                raise
            config = getattr(self, "config", None)
            model_name = (
                getattr(config, "model", None) or getattr(config, "llm_model", "unknown")
                if config
                else "unknown"
            )
            raise sanitize_model_error(
                exc,
                provider=getattr(self, "provider_name", "unknown"),
                model=model_name,
            ) from exc

    async def astream(self, prompt: str):
        """Yield text chunks without changing existing provider interfaces."""
        async for text in self.astream_with_usage(prompt):
            yield text

    @classmethod
    def content(cls, response: Any) -> str:
        raw_content = getattr(response, "content", response)
        return cls._extract_text_content(raw_content).strip()

    async def ainvoke_with_usage(self, prompt: str) -> tuple[str, dict[str, int] | None]:
        """Invoke the model and return ``(text, usage_dict_or_none)``."""
        try:
            model = getattr(self, "model", None)
            if model is not None and hasattr(model, "ainvoke"):
                response = await model.ainvoke(prompt)
                return self.content(response), self.extract_usage(response)
            return await self.ainvoke(prompt), None
        except Exception as exc:
            from app.core.exceptions import AppException, sanitize_model_error
            if isinstance(exc, AppException):
                raise
            provider_name = getattr(self, "provider_name", "unknown")
            config = getattr(self, "config", None)
            model_name = (
                getattr(config, "model", None) or getattr(config, "llm_model", "unknown")
                if config
                else "unknown"
            )
            raise sanitize_model_error(exc, provider=provider_name, model=model_name) from exc

    async def ainvoke_safe(self, prompt: str) -> str:
        try:
            return await self.ainvoke(prompt)
        except Exception as exc:
            from app.core.exceptions import AppException, sanitize_model_error
            if isinstance(exc, AppException):
                raise
            provider_name = getattr(self, "provider_name", "unknown")
            model_name = getattr(self.config, "model", "unknown")
            raise sanitize_model_error(exc, provider=provider_name, model=model_name) from exc


