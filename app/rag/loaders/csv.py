import csv
from pathlib import Path
import sys

from langchain_core.documents import Document

from app.rag.loaders.base import BaseLoader


def _set_csv_max_field_size() -> None:
    """Increase CSV field size limit to handle large document cells."""
    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int = int(max_int / 10)


_set_csv_max_field_size()


class CSVFileLoader(BaseLoader):
    """Loader for CSV files using Python's standard csv module."""

    def load(self, file_path: str | Path) -> list[Document]:
        _set_csv_max_field_size()
        path = Path(file_path)

        def _read_rows(encoding: str) -> list[Document]:
            docs: list[Document] = []
            with open(path, mode="r", encoding=encoding, newline="", errors="strict") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader):
                    content_lines = [
                        f"{col}: {val}" for col, val in row.items() if col is not None
                    ]
                    docs.append(
                        Document(
                            page_content="\n".join(content_lines),
                            metadata={"source": str(path), "row": row_idx},
                        )
                    )
            return docs

        try:
            return _read_rows("utf-8-sig")
        except (UnicodeDecodeError, RuntimeError):
            try:
                return _read_rows("latin-1")
            except Exception:
                raise
