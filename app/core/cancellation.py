import asyncio
import logging
from uuid import UUID

from app.core.redis import get_redis_pool

logger = logging.getLogger(__name__)


class CancellationManager:
    """Coordinates in-process and distributed cancellation signals for RAG runs and document ingestion."""

    def __init__(self) -> None:
        self._events: dict[str, asyncio.Event] = {}
        self._doc_events: dict[str, asyncio.Event] = {}

    def register(self, run_id: str | UUID) -> asyncio.Event:
        """Register an active run and return its cancellation Event."""
        key = str(run_id)
        event = asyncio.Event()
        self._events[key] = event
        logger.debug("[CancellationManager] Registered run %s", key)
        return event

    def unregister(self, run_id: str | UUID) -> None:
        """Unregister a finished run."""
        key = str(run_id)
        self._events.pop(key, None)
        logger.debug("[CancellationManager] Unregistered run %s", key)

    def is_cancelled(self, run_id: str | UUID) -> bool:
        """Check if cancellation was requested for this run."""
        key = str(run_id)
        event = self._events.get(key)
        return event.is_set() if event else False

    async def cancel(self, run_id: str | UUID) -> bool:
        """Signal cancellation to any local or distributed workers running this run."""
        key = str(run_id)
        signalled = False
        event = self._events.get(key)
        if event:
            event.set()
            signalled = True
            logger.info("[CancellationManager] Local cancellation event set for run %s", key)

        redis_pool = get_redis_pool()
        if redis_pool:
            try:
                await redis_pool.publish(f"run_cancellation:{key}", "cancel")
                logger.debug("[CancellationManager] Published cancellation to Redis for run %s", key)
            except Exception as e:
                logger.warning("[CancellationManager] Failed to publish cancellation to Redis: %s", e)

        return signalled

    def register_document(self, document_id: str | UUID) -> asyncio.Event:
        """Register an active document ingestion and return its cancellation Event."""
        key = str(document_id)
        event = asyncio.Event()
        self._doc_events[key] = event
        logger.debug("[CancellationManager] Registered document %s", key)
        return event

    def unregister_document(self, document_id: str | UUID) -> None:
        """Unregister a finished document ingestion."""
        key = str(document_id)
        self._doc_events.pop(key, None)
        logger.debug("[CancellationManager] Unregistered document %s", key)

    async def cancel_document(self, document_id: str | UUID) -> bool:
        """Signal cancellation to any local or distributed workers ingesting this document."""
        key = str(document_id)
        signalled = False
        event = self._doc_events.get(key)
        if event:
            event.set()
            signalled = True
            logger.info("[CancellationManager] Local cancellation event set for document %s", key)

        redis_pool = get_redis_pool()
        if redis_pool:
            try:
                await redis_pool.set(f"doc_cancelled:{key}", "1", ex=3600)
                await redis_pool.publish(f"doc_cancellation:{key}", "cancel")
                logger.debug("[CancellationManager] Published cancellation to Redis for document %s", key)
                signalled = True
            except Exception as e:
                logger.warning("[CancellationManager] Failed to publish cancellation to Redis: %s", e)

        return signalled

    async def check_document_cancelled(self, document_id: str | UUID) -> bool:
        """Check if document ingestion was cancelled locally or in Redis."""
        key = str(document_id)
        event = self._doc_events.get(key)
        if event and event.is_set():
            return True

        redis_pool = get_redis_pool()
        if redis_pool:
            try:
                val = await redis_pool.exists(f"doc_cancelled:{key}")
                if val:
                    return True
            except Exception as e:
                logger.warning("[CancellationManager] Redis check failed for document %s: %s", key, e)

        return False


cancellation_manager = CancellationManager()
