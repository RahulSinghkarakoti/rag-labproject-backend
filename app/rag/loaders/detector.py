import mimetypes
from pathlib import Path


class FileTypeDetector:
    """
    Detect supported document types using file extension and MIME type.
    Excludes source code files to protect RAG retrieval quality.
    """

    SUPPORTED_TYPES = {
        ".pdf": "pdf",
        ".docx": "docx",
        ".dotx": "docx",
        ".pptx": "pptx",
        ".potx": "pptx",
        ".xlsx": "xlsx",
        ".txt": "text",
        ".text": "text",
        ".csv": "csv",
        ".tsv": "csv",
        ".md": "markdown",
        ".markdown": "markdown",
    }

    CODE_EXTENSIONS = {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".java",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
    }

    def detect(self, file_path: str | Path) -> str:
        path = Path(file_path)
        extension = path.suffix.lower()

        if extension in self.CODE_EXTENSIONS:
            raise ValueError(
                f"Code files ('{extension}') are excluded from knowledge base indexing "
                "to prevent retrieval context mismatch."
            )

        file_type = self.SUPPORTED_TYPES.get(extension)
        if file_type:
            return file_type

        mime_type, _ = mimetypes.guess_type(str(path))

        if mime_type == "application/pdf":
            return "pdf"
        elif mime_type in [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword",
        ]:
            return "docx"
        elif mime_type in [
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.ms-powerpoint",
        ]:
            return "pptx"
        elif mime_type in [
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/vnd.ms-excel",
        ]:
            return "xlsx"
        elif mime_type == "text/plain":
            return "text"
        elif mime_type in ["text/csv", "text/tab-separated-values"]:
            return "csv"
        elif mime_type in ["text/markdown", "text/x-markdown"]:
            return "markdown"

        raise ValueError(
            f"Unsupported file type: {extension or mime_type}"
        )
