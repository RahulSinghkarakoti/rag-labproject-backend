import logging
from typing import Any

import httpx

from app.core.config import settings
from app.core.model_config import CLOUD_RERANKING_MODELS
from app.rag.model_registry import ModelRegistry
from app.rag.reranking.base import BaseReranker

logger = logging.getLogger(__name__)

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"


def _load_model(model_name: str):
    return ModelRegistry.get_reranking_model(model_name)


_load_model.cache_clear = ModelRegistry.clear_reranking_models


def _extract_doc_text(document: Any) -> str:
    # Clamp document text length to 1500 chars (~384 tokens) to prevent quadratic attention blowup
    return (getattr(document, "content", "") or str(document))[:1500]


def _select_ranked_documents(
    documents: list[Any],
    scores: list[float],
    *,
    score_threshold: float | None,
    top_k: int,
    return_documents: bool,
) -> list[Any]:
    ranked = sorted(zip(documents, scores, strict=False), key=lambda item: item[1], reverse=True)
    if score_threshold is not None:
        ranked = [item for item in ranked if item[1] >= score_threshold]
    ranked = ranked[:top_k]
    if return_documents:
        for document, score in ranked:
            document.rerank_score = float(score)
        return [document for document, _ in ranked]
    return [score for _, score in ranked]


class CrossEncoderReranker(BaseReranker):
    def __init__(
        self,
        *,
        model: str,
        top_k: int,
        batch_size: int,
        score_threshold: float | None,
        return_documents: bool,
    ):
        self.model = _load_model(model)
        self.top_k = top_k
        self.batch_size = batch_size
        self.score_threshold = score_threshold
        self.return_documents = return_documents

    def rerank(self, queries: list[str], documents: list[Any]):
        if not queries or not documents:
            return []

        pairs = [
            (query, _extract_doc_text(document))
            for query in queries
            for document in documents
        ]
        if not pairs:
            return []

        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        num_docs = len(documents)
        best_scores = [
            max(scores[q_idx * num_docs + d_idx] for q_idx in range(len(queries)))
            for d_idx in range(num_docs)
        ]
        return _select_ranked_documents(
            documents,
            best_scores,
            score_threshold=self.score_threshold,
            top_k=self.top_k,
            return_documents=self.return_documents,
        )


class JinaReranker(BaseReranker):
    """Cloud reranker backed by Jina AI's Rerank API."""

    def __init__(
        self,
        *,
        model: str,
        top_k: int,
        score_threshold: float | None,
        return_documents: bool,
        api_key: str | None = None,
        timeout: float = 15.0,
    ):
        self.model = model
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.return_documents = return_documents
        self.api_key = api_key if api_key is not None else settings.JINA_API_KEY
        self.timeout = timeout

    def rerank(self, queries: list[str], documents: list[Any]):
        if not queries or not documents:
            return []
        if not self.api_key:
            raise ValueError("JINA_API_KEY is not configured")

        doc_texts = [_extract_doc_text(document) for document in documents]
        best_scores = [float("-inf")] * len(documents)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout) as client:
            for query in queries:
                response = client.post(
                    JINA_RERANK_URL,
                    headers=headers,
                    json={
                        "model": self.model,
                        "query": query,
                        "top_n": len(doc_texts),
                        "documents": doc_texts,
                        "return_documents": False,
                    },
                )
                response.raise_for_status()
                for item in response.json().get("results", []):
                    idx = item["index"]
                    score = float(item["relevance_score"])
                    if score > best_scores[idx]:
                        best_scores[idx] = score

        return _select_ranked_documents(
            documents,
            best_scores,
            score_threshold=self.score_threshold,
            top_k=self.top_k,
            return_documents=self.return_documents,
        )


def rerank_documents(queries: list[str], documents: list[Any], config) -> list[Any]:
    effective_top = getattr(config, "top_n", None) or getattr(config, "top_k", 10)
    if config.model in CLOUD_RERANKING_MODELS:
        try:
            return JinaReranker(
                model=config.model,
                top_k=effective_top,
                score_threshold=config.score_threshold,
                return_documents=config.return_documents,
            ).rerank(queries, documents)
        except Exception as exc:
            if not settings.RERANK_FALLBACK_TO_LOCAL:
                raise
            logger.warning(
                "Cloud reranker '%s' failed (%s); falling back to local model '%s'.",
                config.model,
                exc,
                settings.RERANK_LOCAL_FALLBACK_MODEL,
            )
            return CrossEncoderReranker(
                model=settings.RERANK_LOCAL_FALLBACK_MODEL,
                top_k=effective_top,
                batch_size=config.batch_size,
                score_threshold=config.score_threshold,
                return_documents=config.return_documents,
            ).rerank(queries, documents)

    return CrossEncoderReranker(
        model=config.model,
        top_k=effective_top,
        batch_size=config.batch_size,
        score_threshold=config.score_threshold,
        return_documents=config.return_documents,
    ).rerank(queries, documents)
