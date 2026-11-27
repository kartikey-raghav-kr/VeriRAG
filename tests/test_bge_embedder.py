import numpy as np
import pytest
from unittest.mock import patch

from verirag.embeddings.bge import BGEEmbedder
from verirag.schemas import ChunkRecord


def create_chunk(chunk_id, text):
    return ChunkRecord(
        document_id="doc_001",
        filename="research.pdf",
        page_number=1,
        chunk_id=chunk_id,
        text=text,
    )


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_embedder_loads_correct_model_on_cpu(mock_model):
    """Verify that the correct model loads on CPU."""

    BGEEmbedder()

    mock_model.assert_called_once_with(
        "BAAI/bge-small-en-v1.5",
        device="cpu",
    )


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_embedder_rejects_invalid_batch_size(mock_model):
    """Verify that batch size must be positive."""

    with pytest.raises(ValueError):
        BGEEmbedder(batch_size=0)

    mock_model.assert_not_called()


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_encode_returns_embedding_records(mock_model):
    """Verify that text chunks are converted into embedding records."""

    mock_vectors = np.zeros((2, 384), dtype=np.float32)
    mock_vectors[0][0] = 1.0
    mock_vectors[1][1] = 1.0

    mock_model.return_value.encode.return_value = mock_vectors

    embedder = BGEEmbedder()

    chunks = [
        create_chunk("chunk_001", "Artificial intelligence."),
        create_chunk("chunk_002", "Machine learning."),
    ]

    embeddings = embedder.encode(chunks)

    assert len(embeddings) == 2
    assert embeddings[0].chunk_id == "chunk_001"
    assert embeddings[1].chunk_id == "chunk_002"

    assert len(embeddings[0].vector) == 384
    assert len(embeddings[1].vector) == 384


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_encode_uses_normalization_and_batch_size(mock_model):
    """Verify that model inference uses the configured settings."""

    mock_model.return_value.encode.return_value = np.zeros(
        (1, 384),
        dtype=np.float32,
    )

    embedder = BGEEmbedder(batch_size=4)

    chunks = [
        create_chunk("chunk_001", "Artificial intelligence."),
    ]

    embedder.encode(chunks)

    mock_model.return_value.encode.assert_called_once_with(
        ["Artificial intelligence."],
        batch_size=4,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_encode_empty_input_returns_empty_list(mock_model):
    """Verify that empty input does not trigger model inference."""

    embedder = BGEEmbedder()

    result = embedder.encode([])

    assert result == []
    mock_model.return_value.encode.assert_not_called()


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_encode_preserves_chunk_order(mock_model):
    """Verify that embedding records retain input chunk order."""

    mock_vectors = np.zeros((3, 384), dtype=np.float32)

    mock_model.return_value.encode.return_value = mock_vectors

    embedder = BGEEmbedder()

    chunks = [
        create_chunk("chunk_003", "Third passage."),
        create_chunk("chunk_001", "First passage."),
        create_chunk("chunk_002", "Second passage."),
    ]

    embeddings = embedder.encode(chunks)

    assert [item.chunk_id for item in embeddings] == [
        "chunk_003",
        "chunk_001",
        "chunk_002",
    ]


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_encode_query_adds_retrieval_instruction(mock_model):
    """Verify that search queries receive the BGE retrieval instruction."""

    mock_model.return_value.encode.return_value = np.ones(
        (1, 384),
        dtype=np.float32,
    )

    embedder = BGEEmbedder()
    query = "What is artificial intelligence?"

    result = embedder.encode_query(query)

    mock_model.return_value.encode.assert_called_once_with(
        [
            "Represent this sentence for searching relevant passages: "
            "What is artificial intelligence?"
        ],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    assert len(result) == 384


@patch("verirag.embeddings.bge.SentenceTransformer")
def test_encode_query_rejects_empty_query(mock_model):
    """Verify that empty queries are rejected."""

    embedder = BGEEmbedder()

    with pytest.raises(ValueError, match="Query cannot be empty"):
        embedder.encode_query("   ")

    mock_model.return_value.encode.assert_not_called()

