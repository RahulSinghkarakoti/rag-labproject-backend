import csv
import io
import logging
import re
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.chunking.base import BaseChunker

logger = logging.getLogger(__name__)


class StructureAwareMarkdownChunker:
    """
    Splits Markdown content along heading hierarchies (#, ##, ###, ####),
    preserves breadcrumbs (> Section: H1 > H2), and replicates table headers
    when large Markdown tables must be split across chunks.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.sub_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_document(self, doc: Document) -> list[Document]:
        text = doc.page_content or ""
        if not text.strip():
            return []

        base_metadata = dict(doc.metadata) if doc.metadata else {}
        sections = self._parse_heading_sections(text)

        chunks: list[Document] = []
        for breadcrumb, section_text, page_no in sections:
            section_meta = dict(base_metadata)
            if breadcrumb:
                section_meta["section"] = breadcrumb
            if page_no is not None:
                section_meta["page"] = page_no
                section_meta["page_number"] = page_no

            # Check if section has tables or needs sub-chunking
            sub_chunks = self._chunk_section_text(
                section_text, breadcrumb=breadcrumb, metadata=section_meta
            )
            chunks.extend(sub_chunks)

        if not chunks:
            # Fallback for document with no parsed sections
            fallback_docs = self.sub_splitter.create_documents(
                texts=[text],
                metadatas=[base_metadata],
            )
            return fallback_docs

        return chunks

    def _parse_heading_sections(
        self, text: str
    ) -> list[tuple[str, str, int | None]]:
        """
        Parses text into sections based on markdown headings:
        Returns list of (breadcrumb, section_content, page_number).
        """
        lines = text.split("\n")
        sections: list[tuple[str, str, int | None]] = []

        current_hierarchy: dict[int, str] = {}
        current_lines: list[str] = []
        current_page: int | None = None

        heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$")
        page_pattern = re.compile(r"<!--\s*page\s*:\s*(\d+)\s*-->", re.IGNORECASE)

        for line in lines:
            page_match = page_pattern.search(line)
            if page_match:
                try:
                    current_page = int(page_match.group(1))
                except ValueError:
                    pass

            heading_match = heading_pattern.match(line.strip())
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()

                # Flush previous section if it has content
                if current_lines:
                    content = "\n".join(current_lines).strip()
                    if content:
                        breadcrumb = self._build_breadcrumb(current_hierarchy)
                        sections.append((breadcrumb, content, current_page))
                    current_lines = []

                # Update hierarchy
                current_hierarchy[level] = title
                # Clear lower levels
                for k in list(current_hierarchy.keys()):
                    if k > level:
                        del current_hierarchy[k]

                # Keep heading in content
                current_lines.append(line)
            else:
                current_lines.append(line)

        if current_lines:
            content = "\n".join(current_lines).strip()
            if content:
                breadcrumb = self._build_breadcrumb(current_hierarchy)
                sections.append((breadcrumb, content, current_page))

        return sections

    @staticmethod
    def _build_breadcrumb(hierarchy: dict[int, str]) -> str:
        if not hierarchy:
            return ""
        sorted_levels = sorted(hierarchy.keys())
        return " > ".join(hierarchy[lvl] for lvl in sorted_levels)

    def _chunk_section_text(
        self, section_text: str, breadcrumb: str, metadata: dict[str, Any]
    ) -> list[Document]:
        """
        Chunks section text, detecting and preserving Markdown tables with replicated headers.
        """
        if len(section_text) <= self.chunk_size:
            content = self._inject_breadcrumb(section_text, breadcrumb)
            return [Document(page_content=content, metadata=dict(metadata))]

        # If section contains Markdown tables, split table blocks smartly
        has_markdown_table = bool(
            re.search(r"(?m)^\s*\|(?:\s*:?-+:?\s*\|)+\s*$", section_text)
        )
        if has_markdown_table:
            return self._split_markdown_with_tables(
                section_text, breadcrumb, metadata
            )

        # Standard text splitting
        sub_docs = self.sub_splitter.create_documents(
            texts=[section_text],
            metadatas=[metadata],
        )
        for doc in sub_docs:
            doc.page_content = self._inject_breadcrumb(doc.page_content, breadcrumb)
        return sub_docs

    def _split_markdown_with_tables(
        self, text: str, breadcrumb: str, metadata: dict[str, Any]
    ) -> list[Document]:
        """
        Splits text block into chunks while ensuring markdown tables are split
        row-by-row with their header row + delimiter row replicated on every split chunk.
        """
        lines = text.split("\n")
        chunks: list[Document] = []
        current_block: list[str] = []
        in_table = False
        table_headers: list[str] = []

        table_row_pattern = re.compile(r"^\s*\|.*\|\s*$")
        table_delim_pattern = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")

        for line in lines:
            is_table_row = bool(table_row_pattern.match(line))

            if is_table_row and not in_table:
                # Potential start of a table
                in_table = True
                table_headers = [line]
                current_block.append(line)
                continue

            if in_table and is_table_row:
                if len(table_headers) == 1 and table_delim_pattern.match(line):
                    table_headers.append(line)
                current_block.append(line)

                # Check if current block exceeds chunk size
                current_len = sum(len(l) + 1 for l in current_block)
                if current_len >= self.chunk_size:
                    # Emit chunk
                    content = "\n".join(current_block)
                    content = self._inject_breadcrumb(content, breadcrumb)
                    chunks.append(Document(page_content=content, metadata=dict(metadata)))

                    # Start next chunk with replicated table header
                    current_block = list(table_headers)
                continue

            if in_table and not is_table_row:
                # End of table
                in_table = False
                table_headers = []

            current_block.append(line)
            current_len = sum(len(l) + 1 for l in current_block)
            if current_len >= self.chunk_size:
                content = "\n".join(current_block).strip()
                if content:
                    content = self._inject_breadcrumb(content, breadcrumb)
                    chunks.append(Document(page_content=content, metadata=dict(metadata)))
                current_block = []

        if current_block:
            content = "\n".join(current_block).strip()
            if content:
                content = self._inject_breadcrumb(content, breadcrumb)
                chunks.append(Document(page_content=content, metadata=dict(metadata)))

        return chunks

    @staticmethod
    def _inject_breadcrumb(content: str, breadcrumb: str) -> str:
        if not breadcrumb:
            return content
        breadcrumb_prefix = f"> Section: {breadcrumb}\n\n"
        if content.startswith("> Section:") or content.startswith(f"# {breadcrumb}"):
            return content
        return f"{breadcrumb_prefix}{content}"


class StructureAwareTabularChunker:
    """
    Transforms tabular documents (CSV, TSV, spreadsheets) into Markdown tables,
    chunked by row batches. Every chunk replicates the full table header row and delimiter
    so embeddings and LLM retrieval retain full column semantics.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_document(self, doc: Document) -> list[Document]:
        text = doc.page_content or ""
        if not text.strip():
            return []

        base_metadata = dict(doc.metadata) if doc.metadata else {}
        headers = base_metadata.get("headers")
        filename = base_metadata.get("filename") or "Table"

        rows: list[list[str]] = []
        delimiter = "\t" if base_metadata.get("file_type") == "tsv" or "\t" in text[:500] else ","

        # Parse CSV/TSV content
        try:
            reader = csv.reader(io.StringIO(text), delimiter=delimiter)
            all_rows = [row for row in reader if any(cell.strip() for cell in row)]
        except Exception:
            # Fallback simple line split
            all_rows = [[c.strip() for c in line.split(delimiter)] for line in text.split("\n") if line.strip()]

        if not all_rows:
            return []

        if not headers:
            headers = [h.strip() for h in all_rows[0]]
            data_rows = all_rows[1:]
        else:
            # If headers are already in metadata, determine if row 0 is header
            if all_rows and [c.strip() for c in all_rows[0]] == [str(h).strip() for h in headers]:
                data_rows = all_rows[1:]
            else:
                data_rows = all_rows

        if not headers:
            headers = [f"Col_{i+1}" for i in range(len(data_rows[0]) if data_rows else 1)]

        # Construct markdown table header
        header_line = "| " + " | ".join(self._sanitize_cell(h) for h in headers) + " |"
        delim_line = "| " + " | ".join("---" for _ in headers) + " |"
        base_header_str = f"{header_line}\n{delim_line}\n"

        chunks: list[Document] = []
        current_rows: list[str] = []
        batch_start_row = 1
        total_rows = len(data_rows)

        for row_idx, row in enumerate(data_rows, start=1):
            # Pad or trim row to match headers count
            padded_row = [row[i] if i < len(row) else "" for i in range(len(headers))]
            row_line = "| " + " | ".join(self._sanitize_cell(c) for c in padded_row) + " |"
            current_rows.append(row_line)

            candidate_content = (
                f"{base_header_str}" + "\n".join(current_rows)
            )

            if len(candidate_content) >= self.chunk_size:
                section_title = f"{filename} (Rows {batch_start_row} - {row_idx} of {total_rows})"
                chunk_meta = dict(base_metadata)
                chunk_meta["section"] = section_title
                chunk_meta["row_start"] = batch_start_row
                chunk_meta["row_end"] = row_idx
                chunk_meta["total_rows"] = total_rows

                content = f"> Section: {section_title}\n\n{candidate_content}"
                chunks.append(Document(page_content=content, metadata=chunk_meta))

                # Reset for next batch
                current_rows = []
                batch_start_row = row_idx + 1

        if current_rows:
            section_title = f"{filename} (Rows {batch_start_row} - {total_rows} of {total_rows})"
            chunk_meta = dict(base_metadata)
            chunk_meta["section"] = section_title
            chunk_meta["row_start"] = batch_start_row
            chunk_meta["row_end"] = total_rows
            chunk_meta["total_rows"] = total_rows

            final_content = f"{base_header_str}" + "\n".join(current_rows)
            content = f"> Section: {section_title}\n\n{final_content}"
            chunks.append(Document(page_content=content, metadata=chunk_meta))

        return chunks

    @staticmethod
    def _sanitize_cell(cell: Any) -> str:
        text = str(cell or "").replace("\n", " ").replace("\r", " ").replace("|", "\\|").strip()
        return text if text else "-"


class StructureAwareChunker(BaseChunker):
    """
    Master Structure-Aware Document Chunker.
    Dynamically routes documents to Markdown or Tabular structure-aware chunkers
    based on document metadata, headings, tables, or layout structure.
    """

    strategy_name = "structure_aware"

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.markdown_chunker = StructureAwareMarkdownChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.tabular_chunker = StructureAwareTabularChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.recursive_fallback = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split(self, documents: list[Document]) -> list[Document]:
        if not documents:
            return []

        all_chunks: list[Document] = []

        for doc in documents:
            meta = doc.metadata or {}
            file_type = str(meta.get("file_type", "")).lower().strip()
            loader = str(meta.get("loader", "")).lower().strip()
            content = doc.page_content or ""

            # 1. Tabular routing (CSV, TSV, sheets)
            if file_type in ["csv", "tsv", "xlsx"] or "headers" in meta:
                doc_chunks = self.tabular_chunker.split_document(doc)
                all_chunks.extend(doc_chunks)
                continue

            # 2. Markdown or Docling parsed rich document (PDF, DOCX, PPTX loaded via Docling)
            has_markdown_headers = bool(re.search(r"(?m)^#{1,6}\s+", content))
            has_markdown_tables = bool(
                re.search(r"(?m)^\s*\|(?:\s*:?-+:?\s*\|)+\s*$", content)
            )
            is_docling_loaded = loader == "docling"
            is_markdown_file = file_type in ["markdown", "md"]

            if is_docling_loaded or is_markdown_file or has_markdown_headers or has_markdown_tables:
                doc_chunks = self.markdown_chunker.split_document(doc)
                all_chunks.extend(doc_chunks)
                continue

            # 3. Layout / TOC Section Aware Fallback (e.g. PDFLoader fast layout with TOC bookmarks)
            section = meta.get("section")
            page_no = meta.get("page") or meta.get("page_number")

            sub_docs = self.recursive_fallback.create_documents(
                texts=[content],
                metadatas=[meta],
            )
            for sub_doc in sub_docs:
                if section:
                    sub_doc.metadata["section"] = section
                    if not sub_doc.page_content.startswith("> Section:"):
                        sub_doc.page_content = f"> Section: {section}\n\n{sub_doc.page_content}"
                if page_no is not None:
                    sub_doc.metadata["page"] = page_no
                    sub_doc.metadata["page_number"] = page_no

            all_chunks.extend(sub_docs)

        self._add_chunk_metadata(all_chunks)
        return all_chunks
