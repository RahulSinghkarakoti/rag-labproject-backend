import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.rag.loaders.base import BaseLoader

logger = logging.getLogger(__name__)


class DoclingFileLoader(BaseLoader):
    """
    High-fidelity document parser powered by 100% local IBM Docling.
    Converts PDF, DOCX, PPTX, and XLSX into clean, layout-preserved
    GitHub-Flavored Markdown with TableFormer table reconstruction.
    """

    def __init__(self, do_ocr: bool = False, thread_count: int = 2):
        self.do_ocr = do_ocr
        self.thread_count = thread_count
        self._converter: Any = None

    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            pdf_options = PdfPipelineOptions()
            pdf_options.do_ocr = self.do_ocr
            pdf_options.do_table_structure = True

            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                }
            )
        return self._converter

    def load(self, file_path: str | Path) -> list[Document]:
        path = Path(file_path)
        logger.info("Parsing %s with local Docling engine...", path.name)

        converter = self._get_converter()
        conv_res = converter.convert(str(path))
        doc = conv_res.document

        # Export clean Markdown representation with preserved tables and headers
        markdown_text = doc.export_to_markdown()

        # Sanitize any NUL characters for PostgreSQL safety
        markdown_text = markdown_text.replace("\x00", "")

        metadata: dict[str, Any] = {
            "source": str(path),
            "parser": "docling",
            "file_name": path.name,
        }

        # If page count is available
        if hasattr(doc, "pages") and doc.pages:
            metadata["total_pages"] = len(doc.pages)

        return [
            Document(
                page_content=markdown_text,
                metadata=metadata,
            )
        ]
