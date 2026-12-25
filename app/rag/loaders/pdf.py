import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.rag.loaders.base import BaseLoader

logger = logging.getLogger(__name__)


class PDFLoader(BaseLoader):
    """
    Fast, spatial layout-aware PDF loader using pypdf.
    Preserves 2D multi-column layout and extracts document outline/bookmarks
    to annotate chunks with accurate section names and page numbers.
    """

    def load(self, file_path: str | Path) -> list[Document]:
        import pypdf

        path = Path(file_path)
        reader = pypdf.PdfReader(str(path))
        documents: list[Document] = []

        # Extract TOC bookmarks / document outline if available
        page_to_section = self._extract_outline_sections(reader)

        current_section = ""
        total_pages = len(reader.pages)

        for index, page in enumerate(reader.pages):
            # If this page starts a new section in the outline, update current section
            if index in page_to_section:
                current_section = page_to_section[index]

            try:
                text = page.extract_text(extraction_mode="layout") or ""
            except Exception as e:
                logger.debug("pypdf layout extraction failed on page %d: %s. Using default stream.", index, e)
                text = page.extract_text() or ""

            # PostgreSQL text columns reject NUL bytes
            text = text.replace("\x00", "")

            metadata: dict[str, Any] = {
                "source": str(path),
                "page": index,
                "total_pages": total_pages,
            }
            if current_section:
                metadata["section"] = current_section

            documents.append(
                Document(
                    page_content=text,
                    metadata=metadata,
                )
            )

        return documents

    @staticmethod
    def _extract_outline_sections(reader: Any) -> dict[int, str]:
        """Extract bookmarks/outline mapped to 0-indexed page numbers."""
        sections: dict[int, str] = {}
        try:
            def _traverse(items: list, prefix: str = "") -> None:
                for item in items:
                    if isinstance(item, list):
                        _traverse(item, prefix)
                    elif hasattr(item, "title"):
                        title = getattr(item, "title", "").strip()
                        full_title = f"{prefix} > {title}" if prefix else title
                        try:
                            page_idx = reader.get_destination_page_number(item)
                            if page_idx is not None and page_idx not in sections:
                                sections[page_idx] = full_title
                        except Exception:
                            pass

            if getattr(reader, "outline", None):
                _traverse(reader.outline)
        except Exception as exc:
            logger.debug("Failed to extract PDF outline: %s", exc)
        return sections
