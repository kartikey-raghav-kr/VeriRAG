import json

import pytest

from verirag.evaluation.dataset import (
    LoadedEvaluationDataset,
    load_evaluation_dataset,
)
from verirag.evaluation.schemas import EvaluationDataset
from verirag.schemas import ChunkRecord


def make_chunk(
    chunk_id="chunk_1",
    document_id="doc_a",
    page_number=1,
    text=None,
):
    return {
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "page_number": page_number,
        "chunk_id": chunk_id,
        "text": (
            f"Text for {chunk_id}."
            if text is None
            else text
        ),
    }


def make_document(document_id="doc_a", chunks=2, pages=1):
    return {
        "document_id": document_id,
        "filename": f"{document_id}.pdf",
        "pages": pages,
        "chunks": chunks,
        "sha256": "a" * 64,
    }


def make_answerable_query(
    query_id="q1",
    relevant_chunk_ids=None,
):
    return {
        "query_id": query_id,
        "question": "What is chunk one?",
        "category": "direct",
        "relevant_chunk_ids": (
            ["chunk_1"]
            if relevant_chunk_ids is None
            else relevant_chunk_ids
        ),
        "is_answerable": True,
    }


def make_unanswerable_query(query_id="q2"):
    return {
        "query_id": query_id,
        "question": "What is not in the corpus?",
        "category": "unanswerable",
        "relevant_chunk_ids": [],
        "is_answerable": False,
    }


def make_dataset_payload(
    total_chunks=2,
    documents=None,
    queries=None,
):
    if documents is None:
        documents = [make_document("doc_a", chunks=2)]

    if queries is None:
        queries = [make_answerable_query()]

    return {
        "dataset_id": "test_dataset",
        "version": "1.0",
        "description": "Synthetic dataset for loader tests.",
        "corpus_manifest": {
            "total_chunks": total_chunks,
            "chunking": {
                "tokenizer": "test-tokenizer",
                "chunk_size": 510,
                "overlap": 50,
            },
            "documents": documents,
        },
        "queries": queries,
    }


def write_json(path, payload):
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    return path


def write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(record) for record in records)
        + "\n",
        encoding="utf-8",
    )
    return path


def make_valid_files(
    tmp_path,
    dataset_payload=None,
    corpus_records=None,
):
    if dataset_payload is None:
        dataset_payload = make_dataset_payload()

    if corpus_records is None:
        corpus_records = [
            make_chunk("chunk_1"),
            make_chunk("chunk_2"),
        ]

    dataset_path = write_json(
        tmp_path / "dataset.json",
        dataset_payload,
    )
    corpus_path = write_jsonl(
        tmp_path / "chunks.jsonl",
        corpus_records,
    )

    return dataset_path, corpus_path


# --- Successful loading ---------------------------------------------


def test_loads_valid_dataset_and_corpus(tmp_path):
    dataset_path, corpus_path = make_valid_files(tmp_path)

    loaded = load_evaluation_dataset(
        dataset_path,
        corpus_path,
    )

    assert isinstance(loaded, LoadedEvaluationDataset)
    assert isinstance(loaded.dataset, EvaluationDataset)
    assert loaded.dataset.dataset_id == "test_dataset"
    assert [chunk.chunk_id for chunk in loaded.chunks] == [
        "chunk_1",
        "chunk_2",
    ]
    assert all(
        isinstance(chunk, ChunkRecord)
        for chunk in loaded.chunks
    )


def test_loads_unanswerable_query_with_empty_gold(tmp_path):
    payload = make_dataset_payload(
        queries=[
            make_answerable_query(),
            make_unanswerable_query(),
        ]
    )
    dataset_path, corpus_path = make_valid_files(
        tmp_path,
        dataset_payload=payload,
    )

    loaded = load_evaluation_dataset(
        dataset_path,
        corpus_path,
    )

    assert loaded.dataset.queries[1].relevant_chunk_ids == []
    assert loaded.dataset.queries[1].is_answerable is False


def test_accepts_string_paths(tmp_path):
    dataset_path, corpus_path = make_valid_files(tmp_path)

    loaded = load_evaluation_dataset(
        str(dataset_path),
        str(corpus_path),
    )

    assert len(loaded.chunks) == 2


# --- Missing and malformed files ------------------------------------


def test_missing_dataset_file(tmp_path):
    corpus_path = write_jsonl(
        tmp_path / "chunks.jsonl",
        [make_chunk("chunk_1")],
    )

    with pytest.raises(
        FileNotFoundError,
        match="Evaluation dataset file not found",
    ):
        load_evaluation_dataset(
            tmp_path / "missing.json",
            corpus_path,
        )


def test_missing_corpus_file(tmp_path):
    dataset_path = write_json(
        tmp_path / "dataset.json",
        make_dataset_payload(),
    )

    with pytest.raises(
        FileNotFoundError,
        match="Corpus file not found",
    ):
        load_evaluation_dataset(
            dataset_path,
            tmp_path / "missing.jsonl",
        )


def test_malformed_dataset_json(tmp_path):
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        "{not valid json",
        encoding="utf-8",
    )
    corpus_path = write_jsonl(
        tmp_path / "chunks.jsonl",
        [make_chunk("chunk_1"), make_chunk("chunk_2")],
    )

    with pytest.raises(
        ValueError,
        match="Invalid JSON in evaluation dataset",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_invalid_dataset_schema(tmp_path):
    payload = make_dataset_payload()
    del payload["queries"]

    dataset_path = write_json(
        tmp_path / "dataset.json",
        payload,
    )
    corpus_path = write_jsonl(
        tmp_path / "chunks.jsonl",
        [make_chunk("chunk_1"), make_chunk("chunk_2")],
    )

    with pytest.raises(
        ValueError,
        match="Invalid evaluation dataset",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_malformed_corpus_jsonl(tmp_path):
    dataset_path = write_json(
        tmp_path / "dataset.json",
        make_dataset_payload(),
    )
    corpus_path = tmp_path / "chunks.jsonl"
    corpus_path.write_text(
        json.dumps(make_chunk("chunk_1"))
        + "\n{broken\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"Invalid JSON in corpus .* line 2",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_invalid_chunk_record(tmp_path):
    dataset_path = write_json(
        tmp_path / "dataset.json",
        make_dataset_payload(),
    )
    corpus_path = write_jsonl(
        tmp_path / "chunks.jsonl",
        [
            make_chunk("chunk_1", text=""),
            make_chunk("chunk_2"),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Invalid chunk record in corpus",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


# --- Corpus validation ----------------------------------------------


def test_duplicate_chunk_ids(tmp_path):
    dataset_path = write_json(
        tmp_path / "dataset.json",
        make_dataset_payload(),
    )
    corpus_path = write_jsonl(
        tmp_path / "chunks.jsonl",
        [
            make_chunk("chunk_1"),
            make_chunk("chunk_1"),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate chunk ID",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_gold_chunk_id_missing_from_corpus(tmp_path):
    payload = make_dataset_payload(
        queries=[
            make_answerable_query(
                relevant_chunk_ids=["chunk_999"],
            )
        ]
    )
    dataset_path, corpus_path = make_valid_files(
        tmp_path,
        dataset_payload=payload,
    )

    with pytest.raises(
        ValueError,
        match="unknown chunk ID",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_total_chunk_count_mismatch(tmp_path):
    payload = make_dataset_payload(
        total_chunks=3,
        documents=[make_document("doc_a", chunks=3)],
    )
    dataset_path, corpus_path = make_valid_files(
        tmp_path,
        dataset_payload=payload,
        corpus_records=[
            make_chunk("chunk_1"),
            make_chunk("chunk_2"),
        ],
    )

    with pytest.raises(
        ValueError,
        match="total_chunks",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_document_id_mismatch(tmp_path):
    payload = make_dataset_payload(
        documents=[make_document("doc_a", chunks=2)],
    )
    dataset_path, corpus_path = make_valid_files(
        tmp_path,
        dataset_payload=payload,
        corpus_records=[
            make_chunk("chunk_1", document_id="doc_b"),
            make_chunk("chunk_2", document_id="doc_b"),
        ],
    )

    with pytest.raises(
        ValueError,
        match="document IDs do not match",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_per_document_chunk_count_mismatch(tmp_path):
    payload = make_dataset_payload(
        total_chunks=3,
        documents=[
            make_document("doc_a", chunks=2),
            make_document("doc_b", chunks=1),
        ],
    )
    dataset_path, corpus_path = make_valid_files(
        tmp_path,
        dataset_payload=payload,
        corpus_records=[
            make_chunk("chunk_1", document_id="doc_a"),
            make_chunk("chunk_2", document_id="doc_b"),
            make_chunk("chunk_3", document_id="doc_b"),
        ],
    )

    with pytest.raises(
        ValueError,
        match="Per-document chunk counts",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_empty_corpus(tmp_path):
    dataset_path = write_json(
        tmp_path / "dataset.json",
        make_dataset_payload(),
    )
    corpus_path = tmp_path / "chunks.jsonl"
    corpus_path.write_text("", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Corpus file is empty",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )


def test_corpus_with_only_blank_lines_is_empty(tmp_path):
    dataset_path = write_json(
        tmp_path / "dataset.json",
        make_dataset_payload(),
    )
    corpus_path = tmp_path / "chunks.jsonl"
    corpus_path.write_text("\n\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Corpus file is empty",
    ):
        load_evaluation_dataset(
            dataset_path,
            corpus_path,
        )
