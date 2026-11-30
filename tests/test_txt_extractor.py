import pytest

from verirag.schemas import PageRecord
from verirag.txt_extractor import extract_txt


def test_successful_extraction(tmp_path):
    txt_path = tmp_path / "sample.txt"
    txt_path.write_text(
        "Hello VeriRAG.\nSecond line.",
        encoding="utf-8",
    )

    result = extract_txt(txt_path, document_id="doc-001")

    assert isinstance(result, PageRecord)
    assert result.document_id == "doc-001"
    assert result.filename == "sample.txt"
    assert result.page_number == 1
    assert result.text == "Hello VeriRAG.\nSecond line."


def test_preserves_original_filename_and_document_id(tmp_path):
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("text", encoding="utf-8")

    result = extract_txt(txt_path, document_id="my-document")

    assert result.filename == "notes.txt"
    assert result.document_id == "my-document"
    assert result.page_number == 1


def test_utf8_bom_is_handled(tmp_path):
    txt_path = tmp_path / "bom.txt"
    txt_path.write_bytes(
        b"\xef\xbb\xbfHello VeriRAG"
    )

    result = extract_txt(txt_path, document_id="doc-001")

    assert result.text == "Hello VeriRAG"


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="TXT file not found"):
        extract_txt(
            tmp_path / "missing.txt",
            document_id="doc-001",
        )


def test_directory_path_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="TXT file not found"):
        extract_txt(tmp_path, document_id="doc-001")


def test_empty_file_rejected(tmp_path):
    txt_path = tmp_path / "empty.txt"
    txt_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        extract_txt(txt_path, document_id="doc-001")


def test_whitespace_only_file_rejected(tmp_path):
    txt_path = tmp_path / "whitespace.txt"
    txt_path.write_text("   \n\t  ", encoding="utf-8")

    with pytest.raises(ValueError, match="empty or whitespace-only"):
        extract_txt(txt_path, document_id="doc-001")


@pytest.mark.parametrize("document_id", ["", "   ", None, 123])
def test_invalid_document_id_rejected(tmp_path, document_id):
    txt_path = tmp_path / "sample.txt"
    txt_path.write_text("text", encoding="utf-8")

    with pytest.raises(ValueError, match="Document ID cannot be empty"):
        extract_txt(txt_path, document_id=document_id)


def test_invalid_utf8_rejected_not_replaced(tmp_path):
    txt_path = tmp_path / "invalid.txt"
    txt_path.write_bytes(b"Hello \xff\xfeVeriRAG")

    with pytest.raises(ValueError, match="Invalid UTF-8"):
        extract_txt(txt_path, document_id="doc-001")
