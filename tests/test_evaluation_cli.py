import json
from pathlib import Path

import pytest

from verirag.evaluation.cli import (
    BATCH_SIZE,
    DEFAULT_CORPUS_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_OUTPUT_PATH,
    HYBRID_MODEL_NAME,
    K_VALUES,
    REPORT_FILENAME,
    HybridQueryEncoder,
    build_parser,
    main,
)
from verirag.evaluation.dataset import LoadedEvaluationDataset
from verirag.evaluation.runner import IdentityQueryEncoder
from verirag.evaluation.schemas import (
    EvaluationDataset,
    EvaluationQuery,
    EvaluationReport,
    QueryEvaluationResult,
)
from verirag.retrieval.bm25 import BM25Retriever
from verirag.retrieval.hybrid import (
    DEFAULT_RRF_K,
    HybridQuery,
    HybridRetriever,
)
from verirag.schemas import ChunkRecord, EmbeddingRecord


def make_vector(position=0):
    vector = [0.0] * 384
    vector[position] = 1.0
    return vector


def make_chunk():
    return ChunkRecord(
        document_id="doc",
        filename="test.pdf",
        page_number=1,
        chunk_id="c1",
        text="Test chunk text.",
    )


def make_loaded_dataset():
    chunk = make_chunk()

    dataset = EvaluationDataset(
        dataset_id="test_dataset",
        version="1.0",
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
        queries=[
            EvaluationQuery(
                query_id="q1",
                question="What is chunk one?",
                category="direct",
                relevant_chunk_ids=["c1"],
                is_answerable=True,
            ),
            EvaluationQuery(
                query_id="q2",
                question="What is missing?",
                category="unanswerable",
                relevant_chunk_ids=[],
                is_answerable=False,
            ),
        ],
    )

    return LoadedEvaluationDataset(
        dataset=dataset,
        chunks=[chunk],
    )


def make_report():
    metrics = {
        "recall@1": 1.0,
        "recall@3": 1.0,
        "recall@5": 1.0,
        "mrr": 1.0,
    }

    return EvaluationReport(
        dataset_id="test_dataset",
        dataset_version="1.0",
        model_name="fake-bge",
        k_values=[1, 3, 5],
        evaluated_queries=1,
        skipped_queries=1,
        metrics=metrics,
        query_results=[
            QueryEvaluationResult(
                query_id="q1",
                ranked_chunk_ids=["c1"],
                metrics=metrics,
                status="evaluated",
            ),
            QueryEvaluationResult(
                query_id="q2",
                ranked_chunk_ids=[],
                metrics={},
                status="skipped_unanswerable",
            ),
        ],
    )


class FakeBGEEmbedder:
    """Fake embedder. No SentenceTransformer loading."""

    MODEL_NAME = "fake-bge"
    EMBEDDING_DIMENSION = 384

    instances: list["FakeBGEEmbedder"] = []

    def __init__(self, batch_size: int = 8):
        self.batch_size = batch_size
        self.encode_calls: list[list[ChunkRecord]] = []
        self.query_calls: list[str] = []
        FakeBGEEmbedder.instances.append(self)

    def encode(self, chunks):
        self.encode_calls.append(chunks)
        return [
            EmbeddingRecord(
                chunk_id=chunk.chunk_id,
                vector=make_vector(),
            )
            for chunk in chunks
        ]

    def encode_query(self, query):
        self.query_calls.append(query)
        return make_vector()


class FakeDenseRetriever:
    """Fake retriever returning no results."""

    instances: list["FakeDenseRetriever"] = []

    def __init__(self, chunks, embeddings):
        self.chunks = chunks
        self.embeddings = embeddings
        FakeDenseRetriever.instances.append(self)

    def search(self, query_vector, top_k=5):
        return []


class FakeRetrievalEvaluator:
    """Fake evaluator returning a synthetic report."""

    instances: list["FakeRetrievalEvaluator"] = []

    def __init__(self, *, encoder, retriever, model_name, k_values):
        self.encoder = encoder
        self.retriever = retriever
        self.model_name = model_name
        self.k_values = k_values
        self.evaluated_with = None
        FakeRetrievalEvaluator.instances.append(self)

    def evaluate(self, dataset):
        self.evaluated_with = dataset
        return make_report()


def apply_fakes(monkeypatch, loaded=None):
    loaded = loaded if loaded is not None else make_loaded_dataset()
    captured = {}

    def fake_load(dataset_path, corpus_path):
        captured["dataset_path"] = dataset_path
        captured["corpus_path"] = corpus_path
        return loaded

    monkeypatch.setattr(
        "verirag.evaluation.cli.load_evaluation_dataset",
        fake_load,
    )
    monkeypatch.setattr(
        "verirag.evaluation.cli.BGEEmbedder",
        FakeBGEEmbedder,
    )
    monkeypatch.setattr(
        "verirag.evaluation.cli.DenseRetriever",
        FakeDenseRetriever,
    )
    monkeypatch.setattr(
        "verirag.evaluation.cli.RetrievalEvaluator",
        FakeRetrievalEvaluator,
    )

    FakeBGEEmbedder.instances.clear()
    FakeDenseRetriever.instances.clear()
    FakeRetrievalEvaluator.instances.clear()

    return loaded, captured


# --- Successful execution -------------------------------------------


def test_main_runs_successfully_and_saves_json(
    tmp_path,
    monkeypatch,
    capsys,
):
    loaded, _ = apply_fakes(monkeypatch)
    output_path = tmp_path / "reports"

    result = main(
        [
            "--dataset-path",
            str(tmp_path / "dataset.json"),
            "--corpus-path",
            str(tmp_path / "chunks.jsonl"),
            "--output-path",
            str(output_path),
        ]
    )

    assert result == 0

    report_file = output_path / REPORT_FILENAME
    assert report_file.is_file()

    parsed = EvaluationReport.model_validate_json(
        report_file.read_text(encoding="utf-8")
    )
    assert parsed.dataset_id == "test_dataset"
    assert parsed.evaluated_queries == 1
    assert parsed.skipped_queries == 1
    assert parsed.metrics["recall@1"] == 1.0
    assert parsed.metrics["mrr"] == 1.0

    captured = capsys.readouterr()
    assert "Evaluated queries: 1" in captured.out
    assert "Skipped queries: 1" in captured.out
    assert "Recall@1:" in captured.out
    assert "Recall@3:" in captured.out
    assert "Recall@5:" in captured.out
    assert "MRR:" in captured.out
    assert str(report_file) in captured.out


def test_report_json_uses_model_dump_json(
    tmp_path,
    monkeypatch,
):
    apply_fakes(monkeypatch)
    output_path = tmp_path / "reports"

    main(["--output-path", str(output_path)])

    report_file = output_path / REPORT_FILENAME
    payload = json.loads(
        report_file.read_text(encoding="utf-8")
    )

    assert payload["dataset_id"] == "test_dataset"
    assert payload["k_values"] == [1, 3, 5]
    assert payload["query_results"][0]["query_id"] == "q1"


def test_output_directory_created(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)
    output_path = tmp_path / "nested" / "reports"

    assert not output_path.exists()

    main(["--output-path", str(output_path)])

    assert output_path.is_dir()
    assert (output_path / REPORT_FILENAME).is_file()


# --- BGE and retriever wiring ---------------------------------------


def test_bge_batch_size_is_eight(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    main(["--output-path", str(tmp_path / "reports")])

    assert len(FakeBGEEmbedder.instances) == 1
    assert FakeBGEEmbedder.instances[0].batch_size == BATCH_SIZE
    assert BATCH_SIZE == 8


def test_corpus_embeddings_generated_exactly_once(
    tmp_path,
    monkeypatch,
):
    loaded, _ = apply_fakes(monkeypatch)

    main(["--output-path", str(tmp_path / "reports")])

    embedder = FakeBGEEmbedder.instances[0]
    assert len(embedder.encode_calls) == 1
    assert embedder.encode_calls[0] == loaded.chunks


def test_dense_retriever_uses_loaded_chunks_and_embeddings(
    tmp_path,
    monkeypatch,
):
    loaded, _ = apply_fakes(monkeypatch)

    main(["--output-path", str(tmp_path / "reports")])

    retriever = FakeDenseRetriever.instances[0]
    assert retriever.chunks == loaded.chunks
    assert len(retriever.embeddings) == len(loaded.chunks)
    assert retriever.embeddings[0].chunk_id == "c1"


def test_retrieval_evaluator_uses_bge_and_dense_retriever(
    tmp_path,
    monkeypatch,
):
    loaded, _ = apply_fakes(monkeypatch)

    main(["--output-path", str(tmp_path / "reports")])

    embedder = FakeBGEEmbedder.instances[0]
    retriever = FakeDenseRetriever.instances[0]
    evaluator = FakeRetrievalEvaluator.instances[0]

    assert evaluator.encoder is embedder
    assert evaluator.retriever is retriever
    assert evaluator.model_name == embedder.MODEL_NAME
    assert evaluator.k_values == K_VALUES
    assert evaluator.k_values == (1, 3, 5)
    assert evaluator.evaluated_with == loaded.dataset


# --- Argument handling ----------------------------------------------


def test_parser_defaults():
    args = build_parser().parse_args([])

    assert args.dataset_path == DEFAULT_DATASET_PATH
    assert args.corpus_path == DEFAULT_CORPUS_PATH
    assert args.output_path == DEFAULT_OUTPUT_PATH
    assert DEFAULT_OUTPUT_PATH == Path(".tmp/evaluation_reports/")


def test_custom_arguments(tmp_path, monkeypatch):
    loaded, captured = apply_fakes(monkeypatch)

    dataset_path = tmp_path / "custom_dataset.json"
    corpus_path = tmp_path / "custom_chunks.jsonl"
    output_path = tmp_path / "custom_reports"

    main(
        [
            "--dataset-path",
            str(dataset_path),
            "--corpus-path",
            str(corpus_path),
            "--output-path",
            str(output_path),
        ]
    )

    assert captured["dataset_path"] == dataset_path
    assert captured["corpus_path"] == corpus_path
    assert (output_path / REPORT_FILENAME).is_file()


def test_invalid_cli_argument_raises_systemexit():
    with pytest.raises(SystemExit):
        main(["--unknown-argument"])


def test_default_output_directory_is_tmp_evaluation_reports(
    tmp_path,
    monkeypatch,
):
    apply_fakes(monkeypatch)

    monkeypatch.chdir(tmp_path)

    main([])

    assert (
        tmp_path / ".tmp" / "evaluation_reports" / REPORT_FILENAME
    ).is_file()


# --- Failure cases ---------------------------------------------------


def test_missing_dataset_failure(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    def fake_load(dataset_path, corpus_path):
        raise FileNotFoundError("Evaluation dataset file not found")

    monkeypatch.setattr(
        "verirag.evaluation.cli.load_evaluation_dataset",
        fake_load,
    )

    with pytest.raises(FileNotFoundError, match="not found"):
        main(
            [
                "--dataset-path",
                str(tmp_path / "missing.json"),
            ]
        )


def test_missing_corpus_failure(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    def fake_load(dataset_path, corpus_path):
        raise FileNotFoundError("Corpus file not found")

    monkeypatch.setattr(
        "verirag.evaluation.cli.load_evaluation_dataset",
        fake_load,
    )

    with pytest.raises(FileNotFoundError, match="Corpus file not found"):
        main(
            [
                "--corpus-path",
                str(tmp_path / "missing.jsonl"),
            ]
        )


def test_dataset_validation_failure(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    def fake_load(dataset_path, corpus_path):
        raise ValueError("Invalid evaluation dataset")

    monkeypatch.setattr(
        "verirag.evaluation.cli.load_evaluation_dataset",
        fake_load,
    )

    with pytest.raises(ValueError, match="Invalid evaluation dataset"):
        main([])


def test_embedding_generation_failure(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    class FailingEmbedder(FakeBGEEmbedder):
        def encode(self, chunks):
            raise ValueError("embedding failed")

    monkeypatch.setattr(
        "verirag.evaluation.cli.BGEEmbedder",
        FailingEmbedder,
    )

    with pytest.raises(ValueError, match="embedding failed"):
        main(["--output-path", str(tmp_path / "reports")])


def test_evaluation_failure(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    class FailingEvaluator(FakeRetrievalEvaluator):
        def evaluate(self, dataset):
            raise ValueError("evaluation failed")

    monkeypatch.setattr(
        "verirag.evaluation.cli.RetrievalEvaluator",
        FailingEvaluator,
    )

    with pytest.raises(ValueError, match="evaluation failed"):
        main(["--output-path", str(tmp_path / "reports")])


def test_main_is_import_safe():
    import verirag.evaluation.cli as cli

    assert callable(cli.main)
    assert callable(cli.build_parser)


def test_cli_selects_dense(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)
    output_path = tmp_path / "reports"

    main(["--retriever", "dense", "--output-path", str(output_path)])

    evaluator = FakeRetrievalEvaluator.instances[0]
    assert evaluator.model_name == "fake-bge"
    assert isinstance(evaluator.retriever, FakeDenseRetriever)
    assert isinstance(evaluator.encoder, FakeBGEEmbedder)
    assert (output_path / REPORT_FILENAME).is_file()


def test_cli_default_retriever_is_dense(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    main(["--output-path", str(tmp_path / "reports")])

    evaluator = FakeRetrievalEvaluator.instances[0]
    assert evaluator.model_name == "fake-bge"
    assert isinstance(evaluator.retriever, FakeDenseRetriever)


def test_cli_selects_bm25(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)
    output_path = tmp_path / "reports"

    main(["--retriever", "bm25", "--output-path", str(output_path)])

    evaluator = FakeRetrievalEvaluator.instances[0]
    assert evaluator.model_name == "BM25Okapi"
    assert isinstance(evaluator.retriever, BM25Retriever)
    assert isinstance(evaluator.encoder, IdentityQueryEncoder)
    assert FakeBGEEmbedder.instances == []
    assert FakeDenseRetriever.instances == []
    assert (output_path / REPORT_FILENAME).is_file()


def test_cli_rejects_invalid_retriever(monkeypatch):
    apply_fakes(monkeypatch)

    with pytest.raises(SystemExit):
        main(["--retriever", "unknown"])


def test_cli_selects_hybrid(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)
    output_path = tmp_path / "reports"

    main(["--retriever", "hybrid", "--output-path", str(output_path)])

    evaluator = FakeRetrievalEvaluator.instances[0]
    embedder = FakeBGEEmbedder.instances[0]

    assert evaluator.model_name == HYBRID_MODEL_NAME
    assert isinstance(evaluator.retriever, HybridRetriever)
    assert isinstance(evaluator.retriever.dense_retriever, FakeDenseRetriever)
    assert isinstance(evaluator.retriever.bm25_retriever, BM25Retriever)
    assert evaluator.retriever.k == DEFAULT_RRF_K
    assert isinstance(evaluator.encoder, HybridQueryEncoder)
    assert evaluator.encoder.embedder is embedder
    assert evaluator.k_values == K_VALUES

    # BGE + dense constructed once; BM25-only path not used.
    assert len(FakeBGEEmbedder.instances) == 1
    assert len(FakeDenseRetriever.instances) == 1
    assert len(embedder.encode_calls) == 1

    assert (output_path / REPORT_FILENAME).is_file()


def test_hybrid_query_encoder_returns_hybrid_query(monkeypatch):
    apply_fakes(monkeypatch)

    embedder = FakeBGEEmbedder()
    encoder = HybridQueryEncoder(embedder)

    original = "  What is VeriRAG?  "
    result = encoder.encode_query(original)

    assert isinstance(result, HybridQuery)
    assert result.query_text == original
    assert result.query_vector == make_vector()
    assert embedder.query_calls == [original]
    assert len(result.query_vector) == 384


def test_cli_bm25_only_does_not_load_bge(tmp_path, monkeypatch):
    apply_fakes(monkeypatch)

    main(["--retriever", "bm25", "--output-path", str(tmp_path / "reports")])

    assert FakeBGEEmbedder.instances == []
    assert FakeDenseRetriever.instances == []
