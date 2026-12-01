from pathlib import Path

from langchain_core.documents import Document

from app.rag.loaders.base import BaseLoader


class PDFLoader(BaseLoader):
    """Loader for PDF documents using direct pypdf."""

    def load(self, file_path: str | Path) -> list[Document]:
        import pypdf

        path = Path(file_path)
        reader = pypdf.PdfReader(str(path))
        documents: list[Document] = []

        for index, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(path),
                        "page": index,
                    },
                )
            )

        return documents
