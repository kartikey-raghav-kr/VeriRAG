
import numpy as np
import pytest

from verirag.retrieval.dense import DenseRetriever
from verirag.schemas import ChunkRecord, EmbeddingRecord


def make_chunk(chunk_id, page_number=1):
    return ChunkRecord(
        document_id="doc1",
        filename="sample.pdf",
        page_number=page_number,
        chunk_id=chunk_id,
        text=f"Text belonging to {chunk_id}",
    )


def make_vector(position):
    vector = [0.0] * 384
    vector[position] = 1.0
    return vector


def make_embedding(chunk_id, position):
    return EmbeddingRecord(
        chunk_id=chunk_id,
        vector=make_vector(position),
    )


def test_retriever_returns_most_similar_chunk_first():
    chunks = [
        make_chunk("chunk1"),
        make_chunk("chunk2"),
        make_chunk("chunk3"),
    ]
    embeddings = [
        make_embedding("chunk1", 0),
        make_embedding("chunk2", 1),
        make_embedding("chunk3", 2),
    ]

    retriever = DenseRetriever(chunks, embeddings)
    results = retriever.search(make_vector(1), top_k=3)

    assert [result.chunk.chunk_id for result in results] == [
        "chunk2",
        "chunk1",
        "chunk3",
    ]

    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.0)


def test_retriever_returns_original_chunk_metadata():
    chunk = make_chunk("chunk1", page_number=4)

    retriever = DenseRetriever(
        [chunk],
        [make_embedding("chunk1", 0)],
    )

    result = retriever.search(make_vector(0))[0]

    assert result.chunk.document_id == "doc1"
    assert result.chunk.filename == "sample.pdf"
    assert result.chunk.page_number == 4
    assert result.chunk.text == "Text belonging to chunk1"


def test_retriever_supports_more_results_than_available():
    retriever = DenseRetriever(
        [make_chunk("chunk1")],
        [make_embedding("chunk1", 0)],
    )

    results = retriever.search(make_vector(0), top_k=10)

    assert len(results) == 1


def test_retriever_returns_empty_for_empty_index():
    retriever = DenseRetriever([], [])

    assert retriever.search(make_vector(0)) == []


def test_retriever_rejects_duplicate_chunk_ids():
    chunks = [
        make_chunk("chunk1"),
        make_chunk("chunk1"),
    ]

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        DenseRetriever(chunks, [])


def test_retriever_rejects_duplicate_embedding_ids():
    embeddings = [
        make_embedding("chunk1", 0),
        make_embedding("chunk1", 1),
    ]

    with pytest.raises(ValueError, match="Duplicate embedding ID"):
        DenseRetriever([make_chunk("chunk1")], embeddings)


def test_retriever_rejects_mismatched_ids():
    with pytest.raises(ValueError, match="must match exactly"):
        DenseRetriever(
            [make_chunk("chunk1")],
            [make_embedding("different_id", 0)],
        )


def test_retriever_rejects_invalid_top_k():
    retriever = DenseRetriever(
        [make_chunk("chunk1")],
        [make_embedding("chunk1", 0)],
    )

    with pytest.raises(ValueError, match="top_k"):
        retriever.search(make_vector(0), top_k=0)


def test_retriever_rejects_wrong_query_dimensions():
    retriever = DenseRetriever(
        [make_chunk("chunk1")],
        [make_embedding("chunk1", 0)],
    )

    with pytest.raises(ValueError, match="384 dimensions"):
        retriever.search([1.0, 2.0])


def test_retriever_rejects_zero_query_vector():
    retriever = DenseRetriever(
        [make_chunk("chunk1")],
        [make_embedding("chunk1", 0)],
    )

    with pytest.raises(ValueError, match="zero vector"):
        retriever.search([0.0] * 384)


def test_retriever_rejects_non_finite_query_values():
    retriever = DenseRetriever(
        [make_chunk("chunk1")],
        [make_embedding("chunk1", 0)],
    )

    invalid_query = make_vector(0)
    invalid_query[1] = float("nan")

    with pytest.raises(ValueError, match="finite values"):
        retriever.search(invalid_query)

