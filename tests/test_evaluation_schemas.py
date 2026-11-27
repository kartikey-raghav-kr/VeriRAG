import math

import pytest
from pydantic import ValidationError

from verirag.evaluation.schemas import (
    CorpusManifest,
    DocumentManifest,
    EvaluationDataset,
    EvaluationQuery,
    EvaluationReport,
    QueryEvaluationResult,
)


def make_query(**overrides):
    payload = {
        "query_id": "q01",
        "question": "What is the answer?",
        "category": "direct",
        "relevant_chunk_ids": ["chunk_1"],
        "is_answerable": True,
    }
    payload.update(overrides)
    return EvaluationQuery(**payload)


def make_document(**overrides):
    payload = {
        "document_id": "doc_a",
        "filename": "doc_a.pdf",
        "pages": 2,
        "chunks": 3,
        "sha256": "a" * 64,
    }
    payload.update(overrides)
    return DocumentManifest(**payload)


def make_manifest(**overrides):
    payload = {
        "total_chunks": 3,
        "chunking": {
            "tokenizer": "test-tokenizer",
            "chunk_size": 510,
            "overlap": 50,
        },
        "documents": [make_document()],
    }
    payload.update(overrides)
    return CorpusManifest(**payload)


def make_dataset(**overrides):
    payload = {
        "dataset_id": "test_dataset",
        "version": "1.0",
        "description": "A test dataset.",
        "corpus_manifest": make_manifest(),
        "queries": [make_query()],
    }
    payload.update(overrides)
    return EvaluationDataset(**payload)


def make_result(**overrides):
    payload = {
        "query_id": "q01",
        "ranked_chunk_ids": ["chunk_1", "chunk_2"],
        "metrics": {"recall@1": 1.0, "mrr": 1.0},
        "status": "evaluated",
    }
    payload.update(overrides)
    return QueryEvaluationResult(**payload)


def make_report(**overrides):
    payload = {
        "dataset_id": "test_dataset",
        "dataset_version": "1.0",
        "model_name": "test-model",
        "k_values": [1, 3, 5],
        "evaluated_queries": 1,
        "skipped_queries": 0,
        "metrics": {"recall@5": 1.0, "mrr": 1.0},
        "query_results": [make_result()],
    }
    payload.update(overrides)
    return EvaluationReport(**payload)


# --- EvaluationQuery -------------------------------------------------


def test_answerable_query_is_valid():
    query = make_query()

    assert query.query_id == "q01"
    assert query.question == "What is the answer?"
    assert query.category == "direct"
    assert query.relevant_chunk_ids == ["chunk_1"]
    assert query.is_answerable is True


def test_unanswerable_query_is_valid():
    query = make_query(
        query_id="q02",
        question="What is not in the corpus?",
        category="unanswerable",
        relevant_chunk_ids=[],
        is_answerable=False,
    )

    assert query.category == "unanswerable"
    assert query.relevant_chunk_ids == []
    assert query.is_answerable is False


def test_query_id_cannot_be_empty():
    with pytest.raises(ValidationError):
        make_query(query_id="")


def test_query_id_cannot_be_whitespace_only():
    with pytest.raises(ValidationError):
        make_query(query_id="   ")


def test_question_cannot_be_empty():
    with pytest.raises(ValidationError):
        make_query(question="")


def test_question_cannot_be_whitespace_only():
    with pytest.raises(ValidationError):
        make_query(question="   ")


def test_invalid_category_is_rejected():
    with pytest.raises(ValidationError):
        make_query(category="factual")


def test_duplicate_relevant_chunk_ids_are_rejected():
    with pytest.raises(
        ValidationError,
        match="Duplicate relevant chunk IDs",
    ):
        make_query(relevant_chunk_ids=["chunk_1", "chunk_1"])


def test_empty_relevant_chunk_id_is_rejected():
    with pytest.raises(
        ValidationError,
        match="Relevant chunk IDs cannot be empty",
    ):
        make_query(relevant_chunk_ids=[""])


def test_relevant_chunk_ids_are_stripped():
    query = make_query(relevant_chunk_ids=[" chunk_1 "])

    assert query.relevant_chunk_ids == ["chunk_1"]


def test_answerable_query_requires_a_relevant_chunk():
    with pytest.raises(ValidationError, match="at least one"):
        make_query(relevant_chunk_ids=[], is_answerable=True)


def test_unanswerable_query_requires_empty_relevant_chunks():
    with pytest.raises(ValidationError, match="empty"):
        make_query(
            category="unanswerable",
            relevant_chunk_ids=["chunk_1"],
            is_answerable=False,
        )


def test_unanswerable_query_cannot_be_marked_answerable():
    with pytest.raises(
        ValidationError,
        match="cannot be marked answerable",
    ):
        make_query(
            category="unanswerable",
            relevant_chunk_ids=[],
            is_answerable=True,
        )


def test_answerable_category_cannot_be_marked_unanswerable():
    with pytest.raises(
        ValidationError,
        match="must be marked answerable",
    ):
        make_query(
            category="direct",
            relevant_chunk_ids=["chunk_1"],
            is_answerable=False,
        )


# --- CorpusManifest --------------------------------------------------


def test_valid_corpus_manifest():
    manifest = make_manifest()

    assert manifest.total_chunks == 3
    assert manifest.chunking.chunk_size == 510
    assert manifest.documents[0].document_id == "doc_a"


def test_total_chunks_must_match_documents():
    with pytest.raises(ValidationError, match="total_chunks"):
        make_manifest(total_chunks=4)


def test_duplicate_document_ids_are_rejected():
    with pytest.raises(
        ValidationError,
        match="Duplicate document IDs",
    ):
        make_manifest(
            total_chunks=6,
            documents=[make_document(), make_document()],
        )


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(
        ValidationError,
        match="Overlap must be smaller",
    ):
        make_manifest(
            chunking={
                "tokenizer": "test-tokenizer",
                "chunk_size": 50,
                "overlap": 50,
            }
        )


def test_sha256_must_be_a_lowercase_hex_digest():
    with pytest.raises(ValidationError):
        make_manifest(
            documents=[make_document(sha256="not-a-hash")]
        )


def test_empty_documents_are_rejected():
    with pytest.raises(ValidationError):
        make_manifest(total_chunks=3, documents=[])


# --- EvaluationDataset -----------------------------------------------


def test_valid_dataset():
    dataset = make_dataset()

    assert dataset.dataset_id == "test_dataset"
    assert dataset.version == "1.0"
    assert len(dataset.queries) == 1


def test_dataset_rejects_duplicate_query_ids():
    with pytest.raises(
        ValidationError,
        match="Duplicate query IDs",
    ):
        make_dataset(
            queries=[
                make_query(query_id="q01"),
                make_query(
                    query_id="q01",
                    question="Another question?",
                ),
            ]
        )


def test_dataset_requires_at_least_one_query():
    with pytest.raises(ValidationError):
        make_dataset(queries=[])


def test_dataset_accepts_arbitrary_ids():
    dataset = make_dataset(
        dataset_id="custom_dataset",
        corpus_manifest=make_manifest(
            total_chunks=1,
            documents=[
                make_document(
                    document_id="custom_doc",
                    filename="custom.pdf",
                    pages=1,
                    chunks=1,
                )
            ],
        ),
        queries=[
            make_query(
                query_id="custom_query",
                relevant_chunk_ids=["custom_chunk"],
            )
        ],
    )

    assert dataset.queries[0].relevant_chunk_ids == [
        "custom_chunk"
    ]


def test_dataset_description_cannot_be_blank():
    with pytest.raises(ValidationError):
        make_dataset(description="   ")


# --- EvaluationReport ------------------------------------------------


def test_valid_report_sorts_k_values():
    report = make_report(k_values=[5, 1, 3])

    assert report.k_values == [1, 3, 5]
    assert report.evaluated_queries == 1
    assert report.skipped_queries == 0


def test_report_rejects_duplicate_k_values():
    with pytest.raises(
        ValidationError,
        match="k values must be unique",
    ):
        make_report(k_values=[1, 1])


def test_report_rejects_non_positive_k_values():
    with pytest.raises(
        ValidationError,
        match="k values must be positive",
    ):
        make_report(k_values=[0])


def test_report_counts_must_match_results():
    with pytest.raises(ValidationError, match="must equal"):
        make_report(evaluated_queries=1, skipped_queries=1)


def test_report_rejects_duplicate_result_query_ids():
    with pytest.raises(
        ValidationError,
        match="Duplicate query IDs",
    ):
        make_report(
            evaluated_queries=2,
            query_results=[
                make_result(query_id="q01"),
                make_result(query_id="q01"),
            ],
        )


def test_report_rejects_status_count_mismatch():
    with pytest.raises(ValidationError, match="statuses"):
        make_report(
            evaluated_queries=0,
            skipped_queries=1,
            query_results=[make_result(status="evaluated")],
        )


def test_result_rejects_duplicate_ranked_chunk_ids():
    with pytest.raises(
        ValidationError,
        match="Duplicate ranked chunk IDs",
    ):
        make_result(
            ranked_chunk_ids=["chunk_1", "chunk_1"]
        )


def test_report_rejects_non_finite_metrics():
    with pytest.raises(ValidationError, match="finite"):
        make_report(metrics={"mrr": math.nan})


def test_report_rejects_blank_metric_names():
    with pytest.raises(
        ValidationError,
        match="Metric names cannot be empty",
    ):
        make_report(metrics={"   ": 1.0})


def test_invalid_evaluation_status_is_rejected():
    with pytest.raises(ValidationError):
        make_result(status="failed")
