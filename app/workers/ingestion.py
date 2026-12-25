import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.cancellation import cancellation_manager
from app.core.model_config import DEFAULT_EMBEDDING_MODEL, validate_embedding_model
from app.core.redis import get_redis_pool
from app.core.sse import publisher
from app.database.database import AsyncSessionLocal
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase
from app.rag.chunking import ChunkerFactory
from app.rag.embeddings import GeminiEmbedder
from app.rag.loaders import LoaderFactory
from app.rag.loaders.detector import FileTypeDetector
from app.rag.pipeline.ingestion import IngestionCancelledException, IngestionPipeline
from app.rag.vectorstore import PgVectorStore

logger = logging.getLogger(__name__)


async def ingest_document(ctx: dict, document_id: str):
    # Check early cancellation via Redis/manager before doing DB lock
    if await cancellation_manager.check_document_cancelled(document_id):
        logger.info("Document %s was cancelled before worker start; skipping.", document_id)
        return {"document_id": document_id, "status": "cancelled"}

    # Distributed lock to prevent duplicate concurrent ingestion jobs for the same document
    redis = ctx.get("redis") if isinstance(ctx, dict) else None
    if redis is None:
        redis = get_redis_pool()

    lock_key = f"lock:document:ingest:{document_id}"
    lock_acquired = False
    if redis is not None:
        try:
            acquired = await redis.set(lock_key, "locked", nx=True, ex=900)
            if not acquired:
                logger.info(
                    "Document %s is already being ingested by another worker; skipping duplicate job.",
                    document_id,
                )
                return {"document_id": document_id, "status": "duplicate_skipped"}
            lock_acquired = True
        except Exception as lock_err:
            logger.warning("Failed to acquire ingestion lock for %s: %s", document_id, lock_err)

    cancellation_manager.register_document(document_id)

    try:
        async with AsyncSessionLocal() as db:
            # 1. Fetch document with row lock
            result = await db.execute(
                select(Document).where(Document.id == document_id).with_for_update()
            )

            document = result.scalar_one_or_none()
            if document is None:
                logger.info("Document %s not found (likely deleted while queued); skipping ingestion.", document_id)
                return {
                    "document_id": document_id,
                    "status": "cancelled",
                }

            user_channel = "ingestion_channel"
            try:
                kb = await db.scalar(select(KnowledgeBase).where(KnowledgeBase.id == document.knowledge_base_id))
                if kb is None:
                    raise ValueError(f"Knowledge base for document {document_id} not found")
                if kb.user_id is not None:
                    user_channel = f"ingestion_channel:{kb.user_id}"

                # Check if cancelled while waiting
                if await cancellation_manager.check_document_cancelled(document_id):
                    logger.info("Document %s cancelled before marking processing.", document_id)
                    return {"document_id": document_id, "status": "cancelled"}

                # 2. Mark processing
                document.status = "processing"
                await db.commit()
                await publisher.publish(
                    data={
                        "document_id": document_id,
                        "status": "processing",
                        "filename": document.name,
                        "message": "Document ingestion started",
                    },
                    event="ingestion_status",
                    channel=user_channel,
                )

                # Check storage path
                file_path = Path(document.storage_path) if document.storage_path else None
                if not file_path or not file_path.exists():
                    logger.info("Document file %s missing or deleted for %s", file_path, document_id)
                    return {"document_id": document_id, "status": "cancelled"}

                # 3. Build RAG components
                loader = LoaderFactory()
                detector = FileTypeDetector()
                file_type = detector.detect(document.storage_path)

                embedding_config = kb.embedding_config or {}
                embedding_model = embedding_config.get("model", DEFAULT_EMBEDDING_MODEL)
                validate_embedding_model(embedding_model)
                embedder = GeminiEmbedder(model_name=embedding_model)

                chunk_config = kb.chunking_config or {}
                parser_engine = chunk_config.get("parser_engine", "auto")
                chunker = ChunkerFactory.create(
                    strategy=chunk_config.get("strategy", "structure_aware"),
                    chunk_size=chunk_config.get("chunk_size", 1000),
                    chunk_overlap=chunk_config.get("chunk_overlap", 200),
                    file_type=file_type,
                    embedder=embedder,
                )

                async def is_cancelled_check() -> bool:
                    return await cancellation_manager.check_document_cancelled(document_id)

                vector_store = PgVectorStore(db)
                pipeline = IngestionPipeline(
                    loader_factory=loader,
                    chunker=chunker,
                    embedder=embedder,
                    vector_store=vector_store,
                    document_id=document_id,
                    sse_channel=user_channel,
                    is_cancelled=is_cancelled_check,
                    parser_engine=parser_engine,
                    metadata={
                        "filename": document.name,
                        "type": document.mime_type,
                        "file_type": file_type,
                        "size_bytes": document.size_bytes,
                        "storage_path": document.storage_path,
                        "knowledge_base_id": str(document.knowledge_base_id),
                        "embedding_model": embedder.model_name,
                        "embedding_dimension": embedder.dimension(),
                        "chunking_strategy": chunker.strategy_name,
                        "chunking_config": chunk_config,
                        "parser_engine": parser_engine,
                    },
                )

                # 4. Run ingestion
                await pipeline.process(
                    file_path=file_path
                )

                # 5. Mark completed - verify document still exists before updating
                result = await db.execute(
                    select(Document).where(Document.id == document_id)
                )
                document = result.scalar_one_or_none()
                if document is None:
                    logger.info("Document %s was deleted before completion status could be marked.", document_id)
                    return {"document_id": document_id, "status": "cancelled"}

                document.status = "completed"
                await db.commit()
                await publisher.publish(
                    data={
                        "document_id": document_id,
                        "status": "completed",
                        "filename": document.name,
                        "message": "Document ingestion completed",
                    },
                    event="ingestion_status",
                    channel=user_channel,
                )

                return {
                    "document_id": document_id,
                    "status": "completed",
                }

            except IngestionCancelledException as exc:
                await db.rollback()
                logger.info("Document %s ingestion cancelled: %s", document_id, exc)
                return {
                    "document_id": document_id,
                    "status": "cancelled",
                }

            except IntegrityError:
                await db.rollback()
                # Check if this was a foreign key conflict due to deleted document
                result = await db.execute(select(Document.id).where(Document.id == document_id))
                if result.scalar_one_or_none() is None:
                    logger.info("Document %s was deleted during ingestion; chunk insertion cancelled.", document_id)
                    return {
                        "document_id": document_id,
                        "status": "cancelled",
                    }
                raise

            except Exception as exc:
                await db.rollback()

                # Re-fetch/update if necessary
                result = await db.execute(
                    select(Document).where(Document.id == document_id)
                )

                document = result.scalar_one_or_none()

                if document:
                    document.status = "failed"
                    await db.commit()
                    await publisher.publish(
                        data={
                            "document_id": document_id,
                            "status": "failed",
                            "filename": document.name,
                            "error": str(exc),
                            "message": "Document ingestion failed",
                        },
                        event="ingestion_status",
                        channel=user_channel,
                    )
                else:
                    logger.info("Document %s deleted during failure handling.", document_id)
                    return {
                        "document_id": document_id,
                        "status": "cancelled",
                    }

                raise
    finally:
        cancellation_manager.unregister_document(document_id)
        if lock_acquired and redis is not None:
            try:
                await redis.delete(lock_key)
            except Exception as del_err:
                logger.warning("Failed to release ingestion lock for %s: %s", document_id, del_err)
