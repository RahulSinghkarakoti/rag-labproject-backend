import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

from langchain_core.documents import Document

from app.core.sse import publisher
from app.rag.chunking import RecursiveChunker
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.loaders import LoaderFactory
from app.rag.vectorstore import PgVectorStore


class IngestionCancelledException(Exception):
    """Raised when document ingestion is cancelled mid-flight."""
    pass


class IngestionPipeline:
    """
    Orchestrates the document ingestion workflow.
        File → Load → Chunk → Embed → Store
    """

    def __init__(
        self,
        loader_factory: LoaderFactory | None = None,
        chunker: RecursiveChunker | None = None,
        embedder: SentenceTransformerEmbedder | None = None,
        vector_store: PgVectorStore | None = None,
        document_id: str | None = None,
        metadata: dict | None = None,
        sse_channel: str = "ingestion_channel",
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        embedding_batch_size: int = 64,
    ):
        self.loader_factory = loader_factory or LoaderFactory()
        self.chunker = chunker or RecursiveChunker()
        self.embedder = embedder
        self.vector_store = vector_store

        self.document_id = document_id
        self.metadata = metadata or {}
        self.sse_channel = sse_channel
        self.is_cancelled = is_cancelled
        self.embedding_batch_size = embedding_batch_size

    async def _check_cancellation(self, step_name: str) -> None:
        if self.is_cancelled and await self.is_cancelled():
            raise IngestionCancelledException(
                f"Document {self.document_id} ingestion cancelled at step: {step_name}"
            )

    async def process(
        self,
        file_path: str | Path,
    ) -> list[Document]:

        await self._check_cancellation("pre-load")

        target_file = Path(file_path)
        if not target_file.exists():
            raise IngestionCancelledException(
                f"Document file {file_path} not found (likely deleted during ingestion)"
            )

        # 1. Load
        await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document loading",
                    "status": "loading",
                    "file_path": str(file_path)
                    }, event="ingestion_status", channel=self.sse_channel)
        documents = await asyncio.to_thread(self.loader_factory.load, file_path)
        for document in documents:
            # PostgreSQL text columns reject NUL bytes sometimes emitted by PDF extraction.
            document.page_content = document.page_content.replace("\x00", "")
        await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document loaded",
                    "status": "loaded",
                    "file_path": str(file_path),
                    "document_count": len(documents)
                }, event="ingestion_status", channel=self.sse_channel)

        await self._check_cancellation("pre-chunking")

        # 2. Chunk
        await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document chunking",
                    "status": "chunking",
                    "file_path": str(file_path)
                }, event="ingestion_status", channel=self.sse_channel)
        chunks = await asyncio.to_thread(self.chunker.split, documents)
        await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document chunked",
                    "status": "chunked",
                    "file_path": str(file_path),
                    "chunk_count": len(chunks)
                }, event="ingestion_status", channel=self.sse_channel)

        await self._check_cancellation("pre-embedding")

        # 3. Embed
        await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document embedding",
                    "status": "embedding",
                    "file_path": str(file_path)
                }, event="ingestion_status", channel=self.sse_channel)
        embeddings = []
        batch_size = max(1, getattr(self, "embedding_batch_size", 64))
        total_chunks = len(chunks)
        last_reported_count = 0

        for start in range(0, total_chunks, batch_size):
            await self._check_cancellation(f"embedding-batch-{start}")
            batch = chunks[start : start + batch_size]
            batch_embeddings = await asyncio.to_thread(
                self.embedder.embed_documents,
                [chunk.page_content for chunk in batch],
            )
            embeddings.extend(batch_embeddings)
            embedded_count = min(start + batch_size, total_chunks)

            # Throttle SSE to at least 5% progress delta or final batch to minimize Redis I/O
            progress_delta = (embedded_count - last_reported_count) / max(total_chunks, 1)
            if embedded_count == total_chunks or progress_delta >= 0.05 or total_chunks <= batch_size:
                last_reported_count = embedded_count
                await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document embedding progress",
                    "status": "embedding",
                    "file_path": str(file_path),
                    "embedded_count": embedded_count,
                    "total_chunks": total_chunks,
                }, event="ingestion_status", channel=self.sse_channel)
        await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document embedded",
                    "status": "embedded",
                    "file_path": str(file_path),
                    "embedding_count": len(embeddings)
                }, event="ingestion_status", channel=self.sse_channel)

        await self._check_cancellation("pre-storing")

        # 4. Store
        await sendSSE(data={
                    "document_id": self.document_id,
                    "message": "Document storing",
                    "status": "storing",
                    "file_path": str(file_path)
                }, event="ingestion_status", channel=self.sse_channel)
        await self.vector_store.add_documents(
            documents=chunks,
            embeddings=embeddings,
            document_id=self.document_id,
            metadata=[
                {
                    **chunk.metadata,
                    **self.metadata,
                }
                for chunk in chunks
            ],
        )
        await sendSSE(data={
            "document_id": self.document_id,
            "message": "Document stored",
            "status": "stored",
            "file_path": str(file_path),
            "stored_count": len(chunks)
        }, event="ingestion_status", channel=self.sse_channel)
        return chunks


async def sendSSE(data: dict | None = None, event: str = "notification", channel: str = "ingestion_channel") -> None:
    """Helper function to send SSE notifications."""
    try:
        await asyncio.wait_for(
            publisher.publish(event=event, data=data, channel=channel),
            timeout=2,
        )
    except Exception:
        return
