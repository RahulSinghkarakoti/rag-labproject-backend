from pathlib import Path

import pytest

from app.rag.loaders.factory import LoaderFactory


def test_pdf_loader():
    file_path = Path("tests/data/Module_01_SacredTexts.pdf")
    if not file_path.exists():
        pytest.skip(f"Test fixture missing: {file_path}")

    factory = LoaderFactory()

    documents = factory.load(file_path)

    assert len(documents) > 0
    assert documents[0].page_content

    print(f"\nLoaded PDF documents: {len(documents)}")


def test_text_loader():
    file_path = Path("tests/data/RAG Lab — Project Requirements & Technical Specification.md")
    if not file_path.exists():
        pytest.skip(f"Test fixture missing: {file_path}")
    factory = LoaderFactory()

    documents = factory.load(file_path)

    assert len(documents) > 0
    assert documents[0].page_content

    print(f"\nLoaded Text documents: {len(documents)}")


def test_csv_loader_normal(tmp_path: Path):
    file_path = tmp_path / "test.csv"
    file_path.write_text("id,title,content\n1,Introduction,Hello world\n2,Summary,End of file\n", encoding="utf-8")

    factory = LoaderFactory()
    documents = factory.load(file_path)

    assert len(documents) == 2
    assert "Hello world" in documents[0].page_content
    assert "Summary" in documents[1].page_content


def test_csv_loader_large_field(tmp_path: Path):
    # Field size exceeding default limit of 131,072 characters
    large_text = "X" * 200_000
    file_path = tmp_path / "large_field.csv"
    with open(file_path, "w", encoding="utf-8", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["id", "content"])
        writer.writerow(["1", large_text])

    factory = LoaderFactory()
    documents = factory.load(file_path)

    assert len(documents) == 1
    assert large_text in documents[0].page_content


def test_csv_loader_utf8_bom(tmp_path: Path):
    import codecs
    file_path = tmp_path / "bom.csv"
    content = codecs.BOM_UTF8 + b"id,content\n1,BOM text\n"
    file_path.write_bytes(content)

    factory = LoaderFactory()
    documents = factory.load(file_path)

    assert len(documents) == 1
    assert "BOM text" in documents[0].page_content
    # Ensure BOM did not corrupt the first header column name
    assert "id:" in documents[0].page_content


def test_csv_loader_latin1_fallback(tmp_path: Path):
    file_path = tmp_path / "latin1.csv"
    # Write characters valid in latin-1 but invalid in UTF-8
    file_path.write_bytes(b"id,content\n1,Caf\xe9 and na\xefve\n")

    factory = LoaderFactory()
    documents = factory.load(file_path)

    assert len(documents) == 1
    assert "Caf" in documents[0].page_content
