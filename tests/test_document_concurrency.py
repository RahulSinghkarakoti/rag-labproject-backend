from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.core.cancellation import CancellationManager, cancellation_manager
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase
from app.rag.pipeline.ingestion import IngestionCancelledException, IngestionPipeline
from app.rag.vectorstore.pgvector import PgVectorStore
from app.services.document_service import DocumentService
from app.workers.ingestion import ingest_document


@pytest.mark.anyio
async def test_cancellation_manager_document_lifecycle():
    cm = CancellationManager()
    doc_id = str(uuid4())

    # Initially not cancelled
    assert not await cm.check_document_cancelled(doc_id)

    # Register document
    event = cm.register_document(doc_id)
    assert not event.is_set()

    # Cancel document
    signalled = await cm.cancel_document(doc_id)
    assert signalled is True
    assert event.is_set()
    assert await cm.check_document_cancelled(doc_id) is True

    # Unregister document
    cm.unregister_document(doc_id)
    assert await cm.check_document_cancelled(doc_id) is False


@pytest.mark.anyio
async def test_cancellation_manager_redis_integration():
    cm = CancellationManager()
    doc_id = str(uuid4())

    mock_redis = AsyncMock()
    mock_redis.exists.return_value = 1

    with patch("app.core.cancellation.get_redis_pool", return_value=mock_redis):
        # Cancel document publishes and sets key with TTL
        await cm.cancel_document(doc_id)
        mock_redis.set.assert_awaited_once_with(f"doc_cancelled:{doc_id}", "1", ex=3600)
        mock_redis.publish.assert_awaited_once_with(f"doc_cancellation:{doc_id}", "cancel")

        # check_document_cancelled reads redis key
        cancelled = await cm.check_document_cancelled(doc_id)
        assert cancelled is True
        mock_redis.exists.assert_awaited_once_with(f"doc_cancelled:{doc_id}")


@pytest.mark.anyio
async def test_ingestion_pipeline_cancelled_before_load():
    mock_vector_store = AsyncMock()
    mock_embedder = MagicMock()

    async def is_cancelled_true():
        return True

    pipeline = IngestionPipeline(
        vector_store=mock_vector_store,
        embedder=mock_embedder,
        document_id="test-doc",
        is_cancelled=is_cancelled_true,
    )

    with pytest.raises(IngestionCancelledException) as exc_info:
        await pipeline.process(Path("tests/data/sample.txt"))

    assert "pre-load" in str(exc_info.value)
    mock_vector_store.add_documents.assert_not_called()


@pytest.mark.anyio
async def test_ingestion_pipeline_missing_or_deleted_file():
    mock_vector_store = AsyncMock()
    mock_embedder = MagicMock()

    pipeline = IngestionPipeline(
        vector_store=mock_vector_store,
        embedder=mock_embedder,
        document_id="test-doc",
    )

    with pytest.raises(IngestionCancelledException) as exc_info:
        await pipeline.process(Path("tests/data/non_existent_file.pdf"))

    assert "not found (likely deleted during ingestion)" in str(exc_info.value)
    mock_vector_store.add_documents.assert_not_called()


@pytest.mark.anyio
async def test_ingestion_pipeline_cancelled_during_embedding():
    mock_vector_store = AsyncMock()
    mock_embedder = MagicMock()
    mock_embedder.embed_documents.return_value = [[0.1, 0.2]]

    call_count = 0

    async def is_cancelled_midway():
        nonlocal call_count
        call_count += 1
        # False during pre-load, pre-chunk, pre-embed; True on batch embed check
        return call_count >= 4

    pipeline = IngestionPipeline(
        vector_store=mock_vector_store,
        embedder=mock_embedder,
        document_id="test-doc",
        is_cancelled=is_cancelled_midway,
    )

    with pytest.raises(IngestionCancelledException) as exc_info:
        await pipeline.process(Path("tests/data/sample.txt"))

    assert "embedding-batch" in str(exc_info.value)
    mock_vector_store.add_documents.assert_not_called()


@pytest.mark.anyio
async def test_vector_store_parent_document_deleted_before_add():
    mock_db = AsyncMock()
    # Scalar returns None indicating document row does not exist
    mock_db.scalar.return_value = None

    store = PgVectorStore(mock_db)

    doc = MagicMock()
    doc.page_content = "some text"
    doc.metadata = {}

    with pytest.raises(IngestionCancelledException) as exc_info:
        await store.add_documents(
            documents=[doc],
            embeddings=[[0.1, 0.2]],
            document_id=str(uuid4()),
        )

    assert "was deleted before chunks could be saved" in str(exc_info.value)
    mock_db.add_all.assert_not_called()


@pytest.mark.anyio
async def test_vector_store_race_condition_flush_integrity_error():
    mock_db = AsyncMock()
    # First check: document exists; during flush: IntegrityError; second check: document is gone
    mock_db.scalar.side_effect = [uuid4(), None]
    mock_db.flush.side_effect = IntegrityError("FOREIGN KEY violation", params=None, orig=Exception())

    store = PgVectorStore(mock_db)

    doc = MagicMock()
    doc.page_content = "some text"
    doc.metadata = {}

    with pytest.raises(IngestionCancelledException) as exc_info:
        await store.add_documents(
            documents=[doc],
            embeddings=[[0.1, 0.2]],
            document_id=str(uuid4()),
        )

    assert "was deleted during chunk insertion" in str(exc_info.value)


@pytest.mark.anyio
async def test_worker_ingest_document_deleted_while_queued():
    doc_id = str(uuid4())

    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_db.execute.return_value = mock_result

    with patch("app.workers.ingestion.AsyncSessionLocal", return_value=mock_db):
        mock_db.__aenter__.return_value = mock_db
        res = await ingest_document({}, doc_id)

    assert res["status"] == "cancelled"
    assert res["document_id"] == doc_id


@pytest.mark.anyio
async def test_worker_ingest_document_cancelled_mid_flight():
    doc_id = str(uuid4())
    kb_id = uuid4()

    mock_doc = MagicMock()
    mock_doc.id = uuid4()
    mock_doc.knowledge_base_id = kb_id
    mock_doc.name = "sample.txt"
    mock_doc.storage_path = "tests/data/sample.txt"
    mock_doc.status = "uploaded"

    mock_kb = MagicMock()
    mock_kb.user_id = 1
    mock_kb.embedding_config = {}
    mock_kb.chunking_config = {}

    mock_db = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_doc
    mock_db.execute.return_value = mock_result
    mock_db.scalar.return_value = mock_kb

    mock_embedder = MagicMock()
    mock_embedder.model_name = "all-MiniLM-L6-v2"
    mock_embedder.dimension.return_value = 384

    with patch("app.workers.ingestion.AsyncSessionLocal", return_value=mock_db), \
         patch("app.workers.ingestion.publisher.publish", new_callable=AsyncMock), \
         patch("app.workers.ingestion.SentenceTransformerEmbedder", return_value=mock_embedder), \
         patch("app.workers.ingestion.IngestionPipeline.process", side_effect=IngestionCancelledException("Cancelled in worker")):
        mock_db.__aenter__.return_value = mock_db
        res = await ingest_document({}, doc_id)

    assert res["status"] == "cancelled"
    assert res["document_id"] == doc_id
    mock_db.rollback.assert_awaited()


@pytest.mark.anyio
async def test_worker_ingest_document_foreign_key_conflict_recovery():
    doc_id = str(uuid4())
    kb_id = uuid4()

    mock_doc = MagicMock()
    mock_doc.id = uuid4()
    mock_doc.knowledge_base_id = kb_id
    mock_doc.name = "sample.txt"
    mock_doc.storage_path = "tests/data/sample.txt"
    mock_doc.status = "uploaded"

    mock_kb = MagicMock()
    mock_kb.user_id = 1
    mock_kb.embedding_config = {}
    mock_kb.chunking_config = {}

    mock_db = AsyncMock()
    first_doc_result = MagicMock()
    first_doc_result.scalar_one_or_none.return_value = mock_doc

    # When checking after IntegrityError: scalar_one_or_none returns None (document was deleted)
    second_doc_result = MagicMock()
    second_doc_result.scalar_one_or_none.return_value = None

    mock_db.execute.side_effect = [first_doc_result, second_doc_result]
    mock_db.scalar.return_value = mock_kb

    integrity_err = IntegrityError("FOREIGN KEY violation", params=None, orig=Exception())

    mock_embedder = MagicMock()
    mock_embedder.model_name = "all-MiniLM-L6-v2"
    mock_embedder.dimension.return_value = 384

    with patch("app.workers.ingestion.AsyncSessionLocal", return_value=mock_db), \
         patch("app.workers.ingestion.publisher.publish", new_callable=AsyncMock), \
         patch("app.workers.ingestion.SentenceTransformerEmbedder", return_value=mock_embedder), \
         patch("app.workers.ingestion.IngestionPipeline.process", side_effect=integrity_err):
        mock_db.__aenter__.return_value = mock_db
        res = await ingest_document({}, doc_id)

    assert res["status"] == "cancelled"
    assert res["document_id"] == doc_id
    mock_db.rollback.assert_awaited()


@pytest.mark.anyio
async def test_document_service_delete_signals_cancellation():
    project_id = uuid4()
    kb_id = uuid4()
    doc_id = uuid4()
    user_id = 1

    mock_doc = MagicMock()
    mock_doc.id = doc_id
    mock_doc.storage_path = None

    mock_kb = MagicMock()

    mock_db = AsyncMock()
    mock_result_kb = MagicMock()
    mock_result_kb.scalar_one_or_none.return_value = mock_kb

    mock_result_doc = MagicMock()
    mock_result_doc.scalar_one_or_none.return_value = mock_doc

    mock_db.execute.side_effect = [mock_result_kb, mock_result_doc]

    service = DocumentService(mock_db)

    with patch.object(cancellation_manager, "cancel_document", new_callable=AsyncMock) as mock_cancel:
        await service.delete_document(project_id, kb_id, doc_id, user_id)
        mock_cancel.assert_awaited_once_with(doc_id)
        mock_db.delete.assert_awaited_once_with(mock_doc)
        mock_db.commit.assert_awaited_once()
