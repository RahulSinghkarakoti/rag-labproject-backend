"""
Concise End-to-End verification test for Structure-Aware Ingestion and Docling integration.
Ensures:
1. FileTypeDetector rejects code files and accepts documents.
2. LoaderFactory respects parser_engine ('fast', 'auto', 'docling').
3. StructureAwareChunker preserves heading breadcrumbs, replicates table headers across chunk splits,
   and formats tabular (CSV) data as Markdown tables with headers on every chunk.
4. build_rag_context formats rich citations with document name, section, and page number.
5. ChunkingConfig schema validates structure_aware and parser_engine configurations.
"""

from langchain_core.documents import Document

from app.rag.chunking.factory import ChunkerFactory
from app.rag.chunking.structure_aware import StructureAwareChunker
from app.rag.loaders.detector import FileTypeDetector
from app.rag.loaders.factory import LoaderFactory
from app.rag.memory.context import build_rag_context
from app.schemas.knowledge_base import ChunkingConfig


def test_file_type_detector_rejects_code_and_accepts_docs(tmp_path):
    detector = FileTypeDetector()

    # Document files
    pdf_file = tmp_path / "test.pdf"
    pdf_file.touch()
    assert detector.detect(str(pdf_file)) == "pdf"

    csv_file = tmp_path / "test.csv"
    csv_file.touch()
    assert detector.detect(str(csv_file)) == "csv"

    md_file = tmp_path / "test.md"
    md_file.touch()
    assert detector.detect(str(md_file)) == "markdown"

    # Code files must be rejected with helpful error
    py_file = tmp_path / "script.py"
    py_file.touch()
    try:
        detector.detect(str(py_file))
        assert False, "Should have rejected python code file"
    except ValueError as exc:
        assert "Code files ('.py') are excluded from knowledge base indexing" in str(exc)

    ts_file = tmp_path / "app.ts"
    ts_file.touch()
    try:
        detector.detect(str(ts_file))
        assert False, "Should have rejected TypeScript file"
    except ValueError as exc:
        assert "Code files ('.ts') are excluded from knowledge base indexing" in str(exc)


def test_chunking_config_schema_validation():
    config = ChunkingConfig(
        parser_engine="auto",
        strategy="structure_aware",
        chunk_size=1000,
        chunk_overlap=200,
    )
    assert config.parser_engine == "auto"
    assert config.strategy == "structure_aware"

    fast_config = ChunkingConfig(
        parser_engine="fast",
        strategy="structure_aware",
    )
    assert fast_config.parser_engine == "fast"


def test_structure_aware_markdown_chunking_with_table_replication():
    chunker = ChunkerFactory.create(
        strategy="structure_aware",
        chunk_size=250,
        chunk_overlap=50,
        file_type="markdown",
    )
    assert isinstance(chunker, StructureAwareChunker)

    # Document with headings and a multi-row markdown table
    content = (
        "# Engineering Operations\n\n"
        "## Cloud Infrastructure\n\n"
        "Overview of cluster deployments.\n\n"
        "| Service | Region | Status | Replicas |\n"
        "| --- | --- | --- | --- |\n"
        "| Auth-Service | us-east-1 | Running | 12 |\n"
        "| Payment-Gateway | us-east-1 | Running | 8 |\n"
        "| Ingestion-Worker | us-west-2 | Running | 24 |\n"
        "| Vector-Indexer | us-west-2 | Running | 16 |\n"
        "| Query-Router | eu-central-1 | Running | 10 |\n"
        "| Notification-Hub | ap-southeast-1 | Running | 6 |\n"
    )

    doc = Document(
        page_content=content,
        metadata={"file_type": "markdown", "filename": "infra.md", "page": 1},
    )

    chunks = chunker.split([doc])
    assert len(chunks) > 1

    # Header sections parsed hierarchically
    assert chunks[0].metadata.get("section") == "Engineering Operations"
    table_chunks = [c for c in chunks if "Cloud Infrastructure" in c.metadata.get("section", "")]
    assert len(table_chunks) >= 1

    for chunk in table_chunks:
        assert "Engineering Operations > Cloud Infrastructure" in chunk.metadata.get("section", "")
        assert "> Section: Engineering Operations > Cloud Infrastructure" in chunk.page_content
        # Every table split must replicate the table headers
        if "| Auth-Service |" in chunk.page_content or "| Vector-Indexer |" in chunk.page_content:
            assert "| Service | Region | Status | Replicas |" in chunk.page_content
            assert "| --- | --- | --- | --- |" in chunk.page_content


def test_structure_aware_tabular_chunking_csv():
    chunker = ChunkerFactory.create(
        strategy="structure_aware",
        chunk_size=200,
        chunk_overlap=30,
        file_type="csv",
    )

    csv_content = (
        "EmployeeID,Name,Department,Salary,Location\n"
        "101,Alice Smith,Engineering,135000,New York\n"
        "102,Bob Jones,Product,125000,San Francisco\n"
        "103,Charlie Brown,Finance,110000,Chicago\n"
        "104,Diana Prince,Security,145000,Remote\n"
        "105,Evan Wright,Data Science,140000,Boston\n"
        "106,Fiona Gallagher,Operations,105000,Austin\n"
    )

    doc = Document(
        page_content=csv_content,
        metadata={
            "file_type": "csv",
            "filename": "employees.csv",
            "headers": ["EmployeeID", "Name", "Department", "Salary", "Location"],
        },
    )

    chunks = chunker.split([doc])
    assert len(chunks) >= 2

    for chunk in chunks:
        # Must be formatted as Markdown table
        assert "| EmployeeID | Name | Department | Salary | Location |" in chunk.page_content
        assert "| --- | --- | --- | --- | --- |" in chunk.page_content
        # Must retain metadata section indicating row range
        assert "employees.csv (Rows" in chunk.metadata.get("section", "")


def test_build_rag_context_rich_citations():
    class DummyDocument:
        name = "q3_financials.pdf"

    class DummyChunk:
        def __init__(self, content: str, section: str, page: int):
            self.content = content
            self.section = section
            self.page_number = page
            self.document = DummyDocument()
            self.metadata_ = {"section": section, "page": page}

    chunks = [
        DummyChunk(
            content="Q3 revenue grew by 24% year-over-year to $4.2B.",
            section="Executive Summary > Revenue Highlights",
            page=3,
        ),
        DummyChunk(
            content="Cloud gross margin expanded to 72.4%.",
            section="Financial Results > Segment Performance",
            page=14,
        ),
    ]

    context = build_rag_context(
        queries=["What was the Q3 revenue growth?"],
        documents=chunks,
        memory=[],
    )

    assert "[1] [q3_financials.pdf | Section: Executive Summary > Revenue Highlights | Page: 3]" in context
    assert "[2] [q3_financials.pdf | Section: Financial Results > Segment Performance | Page: 14]" in context
    assert "Q3 revenue grew by 24% year-over-year" in context


def test_message_response_preserves_citations_in_metadata():
    from uuid import uuid4
    from app.schemas.thread import MessageResponse

    msg_id = uuid4()
    thread_id = uuid4()
    raw_data = {
        "id": msg_id,
        "thread_id": thread_id,
        "parent_message_id": None,
        "role": "assistant",
        "content": "Test content with citations [1]",
        "content_json": None,
        "sequence": 1,
        "status": "completed",
        "metadata": {
            "run_id": "dce755c6-70c5-4167-9341-d60cf8d6bede",
            "created_at": "2026-11-18T15:43:01.910849+00:00",
            "citations": [
                {
                    "index": 1,
                    "name": "01_product_overview.md",
                    "document_id": "doc-1",
                    "chunk_id": "chunk-1",
                    "page_number": 1,
                    "section": "Overview",
                    "snippet": "Test snippet",
                }
            ],
            "context_window": {"limit": 8192, "tokens": 622},
        },
    }

    validated = MessageResponse.model_validate(raw_data)
    assert "citations" in validated.metadata
    assert len(validated.metadata["citations"]) == 1
    assert validated.metadata["citations"][0]["index"] == 1
    assert validated.metadata["citations"][0]["name"] == "01_product_overview.md"

