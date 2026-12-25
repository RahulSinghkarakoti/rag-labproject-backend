import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document

import app.rag.pipeline.ingestion as ingestion_module
import worker as worker_module
from app.rag.loaders.factory import LoaderFactory
from app.rag.pipeline.ingestion import IngestionCancelledException, IngestionPipeline


def _slow_loader_subprocess(file_path_str: str, parser_engine: str, conn) -> None:
    try:
        time.sleep(30)
        conn.send(("ok", [("never reached", {})]))
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_load_with_cancellation_terminates_subprocess_immediately(tmp_path, monkeypatch):
    sample_file = tmp_path / "slow.pdf"
    sample_file.write_bytes(b"%PDF-1.4")

    monkeypatch.setattr(ingestion_module, "_load_document_in_subprocess", _slow_loader_subprocess)

    cancelled = False

    async def is_cancelled() -> bool:
        return cancelled

    async def trigger_cancel():
        nonlocal cancelled
        await asyncio.sleep(0.3)
        cancelled = True

    pipeline = IngestionPipeline(
        loader_factory=LoaderFactory(),
        document_id="doc-123",
        is_cancelled=is_cancelled,
    )

    start = time.monotonic()
    cancel_task = asyncio.create_task(trigger_cancel())
    with pytest.raises(IngestionCancelledException, match="cancelled"):
        await pipeline._load_with_cancellation(sample_file)
    await cancel_task
    elapsed = time.monotonic() - start

    assert elapsed < 5.0


@pytest.mark.asyncio
async def test_load_with_cancellation_returns_documents_via_subprocess(tmp_path):
    sample_file = tmp_path / "note.md"
    sample_file.write_text("# Hello\n\nWorld", encoding="utf-8")

    async def is_cancelled() -> bool:
        return False

    pipeline = IngestionPipeline(
        loader_factory=LoaderFactory(),
        document_id="doc-456",
        is_cancelled=is_cancelled,
    )

    docs = await pipeline._load_with_cancellation(sample_file)
    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert "Hello" in docs[0].page_content


@pytest.mark.asyncio
async def test_worker_startup_and_shutdown_manage_redis_pool():
    ctx = {}
    with (
        patch.object(worker_module, "init_redis_pool", new=AsyncMock()) as mock_init,
        patch.object(worker_module, "close_redis_pool", new=AsyncMock()) as mock_close,
    ):
        await worker_module.startup(ctx)
        mock_init.assert_awaited_once()

        await worker_module.shutdown(ctx)
        mock_close.assert_awaited_once()
