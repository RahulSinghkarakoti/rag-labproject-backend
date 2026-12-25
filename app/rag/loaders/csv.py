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
    """
    Loader for CSV and TSV files.
    Preserves table headers and column schema for structure-aware tabular chunking.
    """

    def load(self, file_path: str | Path) -> list[Document]:
        _set_csv_max_field_size()
        path = Path(file_path)
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","

        def _read_content(encoding: str) -> tuple[str, list[str], int]:
            with open(path, mode="r", encoding=encoding, newline="", errors="replace") as f:
                reader = csv.reader(f, delimiter=delimiter)
                try:
                    headers = next(reader)
                except StopIteration:
                    return "", [], 0

                headers = [h.strip() for h in headers if h is not None]
                row_count = sum(1 for _ in reader)

            # Re-read raw content for chunker processing
            raw_text = path.read_text(encoding=encoding, errors="replace").replace("\x00", "")
            return raw_text, headers, row_count

        try:
            raw_text, headers, row_count = _read_content("utf-8-sig")
        except Exception:
            raw_text, headers, row_count = _read_content("latin-1")

        metadata = {
            "source": str(path),
            "file_name": path.name,
            "file_type": "csv",
            "headers": headers,
            "total_rows": row_count,
            "delimiter": delimiter,
        }

        return [
            Document(
                page_content=raw_text,
                metadata=metadata,
            )
        ]
