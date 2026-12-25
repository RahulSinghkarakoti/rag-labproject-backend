import asyncio
import multiprocessing
from collections.abc import Awaitable, Callable
from multiprocessing.connection import Connection
from pathlib import Path

from langchain_core.documents import Document

from app.core.sse import publisher
from app.rag.chunking import BaseChunker, RecursiveChunker
from app.rag.embeddings import BaseEmbedder
from app.rag.loaders import LoaderFactory
from app.rag.vectorstore import PgVectorStore


class IngestionCancelledException(Exception):
    """Raised when document ingestion is cancelled mid-flight."""
    pass


def _load_document_in_subprocess(
    file_path_str: str,
    parser_engine: str,
    conn: Connection,
) -> None:
    """Run LoaderFactory.load in an isolated process so Docling can be terminated on cancellation."""
    try:
        docs = LoaderFactory().load(file_path_str, parser_engine=parser_engine)
        payload = [(doc.page_content, dict(doc.metadata or {})) for doc in docs]
        conn.send(("ok", payload))
    except Exception as exc:
        conn.send(("err", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


def _terminate_process(proc) -> None:
    if not proc.is_alive():
        return
    proc.terminate()
    proc.join(timeout=2)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=1)


def _decode_loader_response(conn: Connection) -> list[Document]:
    status_tag, payload = conn.recv()
    if status_tag == "ok":
        return [Document(page_content=text, metadata=meta) for text, meta in payload]
    raise RuntimeError(payload)


class IngestionPipeline:
    """
    Orchestrates the document ingestion workflow.
        File → Load → Chunk → Embed → Store
    """

    def __init__(
        self,
        loader_factory: LoaderFactory | None = None,
        chunker: BaseChunker | None = None,
        embedder: BaseEmbedder | None = None,
        vector_store: PgVectorStore | None = None,
        document_id: str | None = None,
        metadata: dict | None = None,
        sse_channel: str = "ingestion_channel",
        is_cancelled: Callable[[], Awaitable[bool]] | None = None,
        embedding_batch_size: int = 64,
        parser_engine: str = "auto",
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
        self.parser_engine = parser_engine

    async def _check_cancellation(self, step_name: str) -> None:
        if self.is_cancelled and await self.is_cancelled():
            raise IngestionCancelledException(
                f"Document {self.document_id} ingestion cancelled at step: {step_name}"
            )

    async def _load_with_cancellation(self, file_path: str | Path) -> list[Document]:
        """Load document in a killable subprocess when cancellation is enabled for the default LoaderFactory."""
        if self.is_cancelled is None or type(self.loader_factory) is not LoaderFactory:
            return await asyncio.to_thread(
                self.loader_factory.load, file_path, parser_engine=self.parser_engine
            )

        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_load_document_in_subprocess,
            args=(str(file_path), self.parser_engine, child_conn),
            daemon=True,
        )
        proc.start()
        child_conn.close()

        try:
            while True:
                await self._check_cancellation("loading")
                if parent_conn.poll():
                    docs = _decode_loader_response(parent_conn)
                    await asyncio.to_thread(proc.join, 2)
                    return docs
                if not proc.is_alive():
                    await asyncio.to_thread(proc.join, 1)
                    if parent_conn.poll():
                        return _decode_loader_response(parent_conn)
                    raise RuntimeError(
                        f"Document loader subprocess exited unexpectedly with code {proc.exitcode}"
                    )
                await asyncio.sleep(0.2)
        finally:
            parent_conn.close()
            if proc.is_alive():
                await asyncio.to_thread(_terminate_process, proc)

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
        documents = await self._load_with_cancellation(file_path)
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
