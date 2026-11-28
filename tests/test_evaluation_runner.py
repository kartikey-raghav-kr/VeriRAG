import pytest

from verirag.evaluation.runner import IdentityQueryEncoder, RetrievalEvaluator
from verirag.evaluation.schemas import (
    EvaluationDataset,
    EvaluationQuery,
    EvaluationReport,
)
from verirag.retrieval.bm25 import BM25Retriever
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord


def make_result(chunk_id, score=1.0):
    return RetrievalResult(
        chunk=ChunkRecord(
            document_id="doc",
            filename="test.pdf",
            page_number=1,
            chunk_id=chunk_id,
            text=f"Text for {chunk_id}.",
        ),
        score=score,
    )


class FakeEncoder:
    """Deterministic query encoder. No model loading."""

    def __init__(self, vector=None):
        self.vector = (
            vector if vector is not None else [1.0, 0.0]
        )
        self.calls = []

    def encode_query(self, query):
        self.calls.append(query)
        return self.vector


class FakeRetriever:
    """Retriever returning hand-ranked results."""

    def __init__(self, results_by_call=None, default=None):
        self.results_by_call = [
            list(ranked)
            for ranked in (results_by_call or [])
        ]
        self.default = list(default or [])
        self.calls = []

    def search(self, query_vector, top_k):
        self.calls.append(
            {"query_vector": query_vector, "top_k": top_k}
        )

        ranked = (
            self.results_by_call.pop(0)
            if self.results_by_call
            else list(self.default)
        )

        return [
            make_result(chunk_id)
            for chunk_id in ranked[:top_k]
        ]


def make_query(
    query_id="q1",
    question="What is the answer?",
    relevant_chunk_ids=None,
    category="direct",
    is_answerable=True,
):
    if relevant_chunk_ids is None:
        relevant_chunk_ids = ["c1"]

    return EvaluationQuery(
        query_id=query_id,
        question=question,
        category=category,
        relevant_chunk_ids=relevant_chunk_ids,
        is_answerable=is_answerable,
    )


def make_unanswerable_query(
    query_id="q2",
    question="What is missing?",
):
    return make_query(
        query_id=query_id,
        question=question,
        relevant_chunk_ids=[],
        category="unanswerable",
        is_answerable=False,
    )


def make_dataset(
    queries,
    dataset_id="test_dataset",
    version="1.0",
):
    return EvaluationDataset(
        dataset_id=dataset_id,
        version=version,
        description="Test dataset.",
        corpus_manifest={
            "total_chunks": 1,
            "chunking": {
                "tokenizer": "test",
                "chunk_size": 510,
                "overlap": 50,
            },
            "documents": [
                {
                    "document_id": "doc",
                    "filename": "test.pdf",
                    "pages": 1,
                    "chunks": 1,
                    "sha256": "a" * 64,
                }
            ],
        },
        queries=queries,
    )


def make_evaluator(
    encoder=None,
    retriever=None,
    k_values=(1, 3, 5),
    model_name="test-model",
):
    return RetrievalEvaluator(
        encoder=(
            encoder if encoder is not None else FakeEncoder()
        ),
        retriever=(
            retriever
            if retriever is not None
            else FakeRetriever()
        ),
        model_name=model_name,
        k_values=k_values,
    )


# --- Validated report -----------------------------------------------


def test_evaluate_returns_validated_report():
    retriever = FakeRetriever(default=["c1", "c2"])
    evaluator = make_evaluator(retriever=retriever)

    report = evaluator.evaluate(
        make_dataset([make_query(relevant_chunk_ids=["c1"])])
    )

    assert isinstance(report, EvaluationReport)
    assert report.dataset_id == "test_dataset"
    assert report.dataset_version == "1.0"
    assert report.model_name == "test-model"
    assert report.k_values == [1, 3, 5]
    assert report.evaluated_queries == 1
    assert report.skipped_queries == 0
    assert len(report.query_results) == 1
    assert report.query_results[0].status == "evaluated"


def test_model_name_is_stripped():
    evaluator = make_evaluator(model_name="  test-model  ")

    report = evaluator.evaluate(
        make_dataset([make_query()])
    )

    assert report.model_name == "test-model"


# --- Recall@K and MRR -----------------------------------------------


def test_recall_and_mrr_hand_calculated():
    relevant = ["c1", "c2"]
    ranked = ["cx", "c1", "c3", "c4", "c2"]
    retriever = FakeRetriever(default=ranked)
    evaluator = make_evaluator(
        retriever=retriever,
        k_values=(1, 3, 5),
    )

    report = evaluator.evaluate(
        make_dataset([make_query(relevant_chunk_ids=relevant)])
    )

    result = report.query_results[0]

    # recall@1: nothing relevant in top 1.
    assert result.metrics["recall@1"] == 0.0
    # recall@3: c1 at rank 2, one of two relevant.
    assert result.metrics["recall@3"] == pytest.approx(0.5)
    # recall@5: both relevant chunks retrieved.
    assert result.metrics["recall@5"] == pytest.approx(1.0)
    # mrr: first relevant chunk at rank 2.
    assert result.metrics["mrr"] == pytest.approx(0.5)

    assert report.metrics["recall@1"] == 0.0
    assert report.metrics["recall@3"] == pytest.approx(0.5)
    assert report.metrics["recall@5"] == pytest.approx(1.0)
    assert report.metrics["mrr"] == pytest.approx(0.5)


def test_top_k_is_max_k():
    retriever = FakeRetriever(default=[])
    evaluator = make_evaluator(
        retriever=retriever,
        k_values=(1, 3, 5),
    )

    evaluator.evaluate(make_dataset([make_query()]))

    assert retriever.calls[0]["top_k"] == 5


def test_query_with_no_relevant_retrieved_scores_zero():
    retriever = FakeRetriever(default=["c1", "c2"])
    evaluator = make_evaluator(retriever=retriever)

    report = evaluator.evaluate(
        make_dataset([make_query(relevant_chunk_ids=["c9"])])
    )

    assert report.query_results[0].status == "evaluated"
    assert report.metrics["recall@1"] == 0.0
    assert report.metrics["recall@3"] == 0.0
    assert report.metrics["recall@5"] == 0.0
    assert report.metrics["mrr"] == 0.0
    assert report.evaluated_queries == 1


def test_empty_ranked_list_scores_zero():
    retriever = FakeRetriever(default=[])
    evaluator = make_evaluator(retriever=retriever)

    report = evaluator.evaluate(make_dataset([make_query()]))

    result = report.query_results[0]
    assert result.status == "evaluated"
    assert result.ranked_chunk_ids == []
    assert result.metrics["recall@1"] == 0.0
    assert result.metrics["mrr"] == 0.0
    assert report.metrics["mrr"] == 0.0


def test_macro_average_across_queries():
    retriever = FakeRetriever(
        results_by_call=[["c1"], ["cx"]]
    )
    evaluator = make_evaluator(
        retriever=retriever,
        k_values=(1, 3, 5),
    )

    queries = [
        make_query(query_id="q1", relevant_chunk_ids=["c1"]),
        make_query(query_id="q2", relevant_chunk_ids=["c1"]),
    ]
    report = evaluator.evaluate(make_dataset(queries))

    # q1 recall@1 = 1.0, q2 recall@1 = 0.0.
    assert report.metrics["recall@1"] == pytest.approx(0.5)
    # MRR = (1.0 + 0.0) / 2.
    assert report.metrics["mrr"] == pytest.approx(0.5)
    assert report.evaluated_queries == 2


# --- Unanswerable queries -------------------------------------------


def test_unanswerable_query_skipped():
    encoder = FakeEncoder()
    retriever = FakeRetriever(default=["c1"])
    evaluator = make_evaluator(
        encoder=encoder,
        retriever=retriever,
    )

    queries = [
        make_query(query_id="q1", relevant_chunk_ids=["c1"]),
        make_unanswerable_query(query_id="q2"),
    ]
    report = evaluator.evaluate(make_dataset(queries))

    assert report.evaluated_queries == 1
    assert report.skipped_queries == 1
    assert report.query_results[0].status == "evaluated"
    assert (
        report.query_results[1].status
        == "skipped_unanswerable"
    )
    assert report.query_results[1].ranked_chunk_ids == []
    assert report.query_results[1].metrics == {}
    assert encoder.calls == ["What is the answer?"]
    assert len(retriever.calls) == 1


def test_unanswerable_never_invokes_encoder_or_retriever():
    encoder = FakeEncoder()
    retriever = FakeRetriever(default=["c1"])
    evaluator = make_evaluator(
        encoder=encoder,
        retriever=retriever,
    )

    report = evaluator.evaluate(
        make_dataset([make_unanswerable_query()])
    )

    assert encoder.calls == []
    assert retriever.calls == []
    assert report.evaluated_queries == 0
    assert report.skipped_queries == 1
    assert report.metrics == {}
    assert isinstance(report, EvaluationReport)


def test_no_answerable_queries_returns_empty_metrics():
    evaluator = make_evaluator()

    queries = [
        make_unanswerable_query(query_id="q1"),
        make_unanswerable_query(
            query_id="q2",
            question="Another missing question?",
        ),
    ]
    report = evaluator.evaluate(make_dataset(queries))

    assert report.evaluated_queries == 0
    assert report.skipped_queries == 2
    assert report.metrics == {}
    assert all(
        result.status == "skipped_unanswerable"
        for result in report.query_results
    )


# --- Ranked results validation --------------------------------------


def test_duplicate_chunk_ids_in_results_rejected():
    retriever = FakeRetriever(
        default=["c1", "c1", "c2"]
    )
    evaluator = make_evaluator(retriever=retriever)

    with pytest.raises(
        ValueError,
        match="duplicate chunk IDs",
    ):
        evaluator.evaluate(make_dataset([make_query()]))


def test_order_preserved():
    retriever = FakeRetriever(
        results_by_call=[["c1"], ["c1"], ["c1"]]
    )
    evaluator = make_evaluator(retriever=retriever)

    queries = [
        make_query(query_id="q3"),
        make_query(query_id="q1"),
        make_query(query_id="q2"),
    ]
    report = evaluator.evaluate(make_dataset(queries))

    assert [
        result.query_id for result in report.query_results
    ] == ["q3", "q1", "q2"]


# --- k_values --------------------------------------------------------


def test_k_values_validated_and_sorted():
    retriever = FakeRetriever(default=["c1"])
    evaluator = make_evaluator(
        retriever=retriever,
        k_values=(5, 1, 3),
    )

    report = evaluator.evaluate(make_dataset([make_query()]))

    assert evaluator.k_values == [1, 3, 5]
    assert evaluator.max_k == 5
    assert report.k_values == [1, 3, 5]
    assert "recall@1" in report.metrics
    assert "recall@3" in report.metrics
    assert "recall@5" in report.metrics
    assert "mrr" in report.metrics


def test_default_k_values():
    evaluator = make_evaluator()

    assert evaluator.k_values == [1, 3, 5]
    assert evaluator.max_k == 5


@pytest.mark.parametrize(
    "k_values",
    [
        [],
        [0],
        [-1],
        [1, 1],
        [1.5],
        [True],
        [1, True],
        [1, "3"],
        None,
        1,
    ],
)
def test_invalid_k_values_rejected(k_values):
    with pytest.raises(ValueError):
        RetrievalEvaluator(
            encoder=FakeEncoder(),
            retriever=FakeRetriever(),
            model_name="test-model",
            k_values=k_values,
        )


# --- Constructor validation -----------------------------------------


def test_encoder_must_not_be_none():
    with pytest.raises(ValueError, match="encoder"):
        RetrievalEvaluator(
            encoder=None,
            retriever=FakeRetriever(),
            model_name="test-model",
        )


def test_retriever_must_not_be_none():
    with pytest.raises(ValueError, match="retriever"):
        RetrievalEvaluator(
            encoder=FakeEncoder(),
            retriever=None,
            model_name="test-model",
        )


def test_model_name_is_required():
    with pytest.raises(TypeError):
        RetrievalEvaluator(
            encoder=FakeEncoder(),
            retriever=FakeRetriever(),
        )


@pytest.mark.parametrize(
    "model_name",
    ["", "   ", 123, None],
)
def test_invalid_model_name_rejected(model_name):
    with pytest.raises(ValueError, match="model_name"):
        RetrievalEvaluator(
            encoder=FakeEncoder(),
            retriever=FakeRetriever(),
            model_name=model_name,
        )


def test_bm25_evaluation_through_existing_runner():
    chunk = ChunkRecord(
        document_id="doc",
        filename="test.pdf",
        page_number=1,
        chunk_id="c1",
        text="machine learning model",
    )

    retriever = BM25Retriever([chunk])
    evaluator = RetrievalEvaluator(
        encoder=IdentityQueryEncoder(),
        retriever=retriever,
        model_name="BM25Okapi",
        k_values=(1, 3, 5),
    )

    dataset = make_dataset(
        [
            make_query(
                question="machine learning",
                relevant_chunk_ids=["c1"],
            )
        ]
    )

    report = evaluator.evaluate(dataset)

    assert isinstance(report, EvaluationReport)
    assert report.model_name == "BM25Okapi"
    assert report.evaluated_queries == 1
    assert report.metrics["recall@1"] == 1.0
    assert report.metrics["recall@3"] == 1.0
    assert report.metrics["recall@5"] == 1.0
    assert report.metrics["mrr"] == 1.0
    assert report.query_results[0].ranked_chunk_ids == ["c1"]
