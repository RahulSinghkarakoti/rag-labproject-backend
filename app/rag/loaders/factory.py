import logging
from pathlib import Path

from langchain_core.documents import Document

from app.rag.loaders.detector import FileTypeDetector
from app.rag.loaders.docling import DoclingFileLoader
from app.rag.loaders.pdf import PDFLoader
from app.rag.loaders.registry import LoaderRegistry

logger = logging.getLogger(__name__)


class LoaderFactory:
    """
    Automatically detects a file type and creates
    the appropriate loader, honoring the parser_engine setting
    with automatic graceful fallback.
    """

    def __init__(
        self,
        registry: LoaderRegistry | None = None,
        detector: FileTypeDetector | None = None,
    ):
        self.registry = registry or LoaderRegistry()
        self.detector = detector or FileTypeDetector()

    def get_loader(
        self,
        file_path: str | Path,
        parser_engine: str = "auto",
    ):
        file_type = self.detector.detect(file_path)

        if file_type == "pdf":
            if parser_engine == "fast":
                return self.registry.get("pdf")
            else:
                return DoclingFileLoader()

        return self.registry.get(file_type)

    def load(
        self,
        file_path: str | Path,
        parser_engine: str = "auto",
    ) -> list[Document]:
        file_type = self.detector.detect(file_path)

        if file_type == "pdf" and parser_engine in ["auto", "docling"]:
            try:
                loader = DoclingFileLoader()
                return loader.load(file_path)
            except Exception as exc:
                if parser_engine == "auto":
                    logger.warning(
                        "Docling parsing failed for '%s': %s. Falling back to Fast PDFLoader.",
                        file_path,
                        exc,
                    )
                    return PDFLoader().load(file_path)
                raise

        loader = self.get_loader(file_path, parser_engine=parser_engine)
        return loader.load(file_path)
