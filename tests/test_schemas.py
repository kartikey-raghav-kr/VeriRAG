import pytest
from pydantic import ValidationError

from verirag.schemas import ChunkRecord, EmbeddingRecord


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


def test_embedding_record_valid():
    """Verify that a valid 384-dimensional embedding is accepted."""

    vector = [0.1] * 384

    embedding = EmbeddingRecord(
        chunk_id="doc_001_p1_c1",
        vector=vector,
    )

    assert embedding.chunk_id == "doc_001_p1_c1"
    assert len(embedding.vector) == 384


def test_embedding_record_vector_too_short():
    """Verify that vectors shorter than 384 dimensions are rejected."""

    with pytest.raises(ValidationError):
        EmbeddingRecord(
            chunk_id="doc_001_p1_c1",
            vector=[0.1] * 383,
        )


def test_embedding_record_vector_too_long():
    """Verify that vectors longer than 384 dimensions are rejected."""

    with pytest.raises(ValidationError):
        EmbeddingRecord(
            chunk_id="doc_001_p1_c1",
            vector=[0.1] * 385,
        )


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf")])
def test_embedding_record_rejects_non_finite_values(invalid_value):
    """Verify that NaN and infinite values are rejected."""

    vector = [0.1] * 384
    vector[0] = invalid_value

    with pytest.raises(ValidationError):
        EmbeddingRecord(
            chunk_id="doc_001_p1_c1",
            vector=vector,
        )
