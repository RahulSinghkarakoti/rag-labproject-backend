from pathlib import Path
from langchain_core.documents import Document
from app.rag.loaders.base import BaseLoader


class MarkdownFileLoader(BaseLoader):
    """
    Dedicated loader for Markdown documents (.md, .markdown).
    Preserves raw markdown headings, tables, and code blocks.
    """

    def load(self, file_path: str | Path) -> list[Document]:
        path = Path(file_path)
        content = path.read_text(encoding="utf-8", errors="replace")
        content = content.replace("\x00", "")

        return [
            Document(
                page_content=content,
                metadata={
                    "source": str(path),
                    "file_type": "markdown",
                },
            )
        ]
