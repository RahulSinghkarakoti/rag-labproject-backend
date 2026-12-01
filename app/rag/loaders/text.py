from pathlib import Path

from langchain_core.documents import Document

from app.rag.loaders.base import BaseLoader


class TextFileLoader(BaseLoader):
    """
    Loader for plain text files using standard library.
    """

    def load(self, file_path: str | Path) -> list[Document]:
        path = Path(file_path)
        content = path.read_text(encoding="utf-8", errors="replace")
        return [
            Document(
                page_content=content,
                metadata={"source": str(path)},
            )
        ]
