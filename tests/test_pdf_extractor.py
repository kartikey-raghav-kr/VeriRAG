import pymupdf
from pymupdf import FileDataError
import pytest

from verirag.pdf_extractor import extract_pdf


def create_test_pdf(pdf_path):
    """Create a small two-page PDF for testing."""

    document = pymupdf.open()

    page_one = document.new_page()
    page_one.insert_text((72, 72), "VeriRAG test document page one.")

    page_two = document.new_page()
    page_two.insert_text((72, 72), "VeriRAG test document page two.")

    document.save(pdf_path)
    document.close()


def test_extract_pdf_success(tmp_path):
    """Verify successful extraction from a two-page PDF."""

    pdf_path = tmp_path / "test_document.pdf"
    create_test_pdf(pdf_path)

    report = extract_pdf(pdf_path, document_id="test_doc_001")

    assert report.status == "success"
    assert report.total_pages == 2
    assert len(report.extracted_pages) == 2
    assert report.skipped_pages == []

    first_page = report.extracted_pages[0]

    assert first_page.document_id == "test_doc_001"
    assert first_page.filename == "test_document.pdf"
    assert first_page.page_number == 1
    assert "page one" in first_page.text.lower()


def test_extract_pdf_missing_file(tmp_path):
    """Verify that a missing PDF raises FileNotFoundError."""

    missing_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf(missing_path, document_id="missing_doc")


def test_extract_pdf_invalid_file(tmp_path):
    """Verify that an invalid PDF raises FileDataError."""

    invalid_path = tmp_path / "invalid.pdf"
    invalid_path.write_text("This is not a valid PDF.")

    with pytest.raises(FileDataError):
        extract_pdf(invalid_path, document_id="invalid_doc")

def test_extract_pdf_empty_document_id(tmp_path):
    """Verify that an empty document ID is rejected."""

    pdf_path = tmp_path / "test_document.pdf"
    create_test_pdf(pdf_path)

    with pytest.raises(ValueError, match="Document ID cannot be empty"):
        extract_pdf(pdf_path, document_id="")
