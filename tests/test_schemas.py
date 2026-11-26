import pytest
from pydantic import ValidationError

from verirag.schemas import ChunkRecord


def test_chunk_record_valid():
    """Verify that a valid chunk record can be created."""

    chunk = ChunkRecord(
        document_id="doc_001",
        filename="research.pdf",
        page_number=3,
        chunk_id="doc_001_p3_c1",
        text="This is a sample text chunk.",
    )

    assert chunk.document_id == "doc_001"
    assert chunk.filename == "research.pdf"
    assert chunk.page_number == 3
    assert chunk.chunk_id == "doc_001_p3_c1"
    assert chunk.text == "This is a sample text chunk."


def test_chunk_record_invalid_page_number():
    """Verify that page numbers must be positive."""

    with pytest.raises(ValidationError):
        ChunkRecord(
            document_id="doc_001",
            filename="research.pdf",
            page_number=0,
            chunk_id="doc_001_p3_c1",
            text="Sample text.",
        )


def test_chunk_record_empty_text():
    """Verify that empty chunk text is rejected."""

    with pytest.raises(ValidationError):
        ChunkRecord(
            document_id="doc_001",
            filename="research.pdf",
            page_number=3,
            chunk_id="doc_001_p3_c1",
            text="   ",
        )


def test_chunk_record_empty_chunk_id():
    """Verify that an empty chunk ID is rejected."""

    with pytest.raises(ValidationError):
        ChunkRecord(
            document_id="doc_001",
            filename="research.pdf",
            page_number=3,
            chunk_id="",
            text="Sample text.",
        )
