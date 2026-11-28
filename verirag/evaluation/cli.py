"""Command-line interface for retrieval evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from verirag.embeddings.bge import BGEEmbedder
from verirag.evaluation.dataset import load_evaluation_dataset
from verirag.evaluation.runner import (
    IdentityQueryEncoder,
    RetrievalEvaluator,
)
from verirag.evaluation.schemas import EvaluationReport
from verirag.retrieval.bm25 import BM25Retriever
from verirag.retrieval.dense import DenseRetriever
from verirag.retrieval.hybrid import (
    DEFAULT_RRF_K,
    HybridQuery,
    HybridRetriever,
)

DEFAULT_DATASET_PATH = Path("data/evaluation/retrieval_v1.json")
DEFAULT_CORPUS_PATH = Path("data/evaluation/corpus/chunks.jsonl")
DEFAULT_OUTPUT_PATH = Path(".tmp/evaluation_reports/")
REPORT_FILENAME = "evaluation_report.json"
K_VALUES = (1, 3, 5)
BATCH_SIZE = 8
RETRIEVER_CHOICES = ("dense", "bm25", "hybrid")
DEFAULT_RETRIEVER = "dense"
BM25_MODEL_NAME = "BM25Okapi"
HYBRID_MODEL_NAME = "HybridRRF"


class HybridQueryEncoder:
    """Adapt query text to both dense and lexical representations."""

    def __init__(self, embedder: BGEEmbedder) -> None:
        self.embedder = embedder

    def encode_query(self, query: str) -> HybridQuery:
        """Return original text plus a BGE query vector."""

        return HybridQuery(
            query_text=query,
            query_vector=self.embedder.encode_query(query),
        )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="verirag-evaluation",
        description=(
            "Evaluate dense, BM25, and hybrid retrieval on a "
            "labelled VeriRAG benchmark."
        ),
    )

    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the evaluation dataset JSON.",
    )

    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="Path to the corpus JSONL file.",
    )

    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Output directory for the JSON report. "
            "Created if it does not exist."
        ),
    )

    parser.add_argument(
        "--retriever",
        choices=RETRIEVER_CHOICES,
        default=DEFAULT_RETRIEVER,
        help="Retrieval baseline to evaluate.",
    )

    return parser


def _format_metric(
    metrics: dict[str, float],
    key: str,
) -> str:
    """Format a metric for concise console output."""

    value = metrics.get(key)

    if value is None:
        return "N/A"

    return f"{value:.4f}"


def _print_summary(
    report: EvaluationReport,
    report_path: Path,
) -> None:
    """Print a concise evaluation summary."""

    print(f"Evaluated queries: {report.evaluated_queries}")
    print(f"Skipped queries: {report.skipped_queries}")
    print(
        "Recall@1: "
        f"{_format_metric(report.metrics, 'recall@1')}"
    )
    print(
        "Recall@3: "
        f"{_format_metric(report.metrics, 'recall@3')}"
    )
    print(
        "Recall@5: "
        f"{_format_metric(report.metrics, 'recall@5')}"
    )
    print(f"MRR: {_format_metric(report.metrics, 'mrr')}")
    print(f"Report path: {report_path}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run retrieval evaluation and save a JSON report."""

    args = build_parser().parse_args(argv)

    loaded = load_evaluation_dataset(
        args.dataset_path,
        args.corpus_path,
    )

    if args.retriever == "bm25":
        retriever = BM25Retriever(loaded.chunks)
        encoder = IdentityQueryEncoder()
        model_name = BM25_MODEL_NAME
    elif args.retriever == "hybrid":
        embedder = BGEEmbedder(batch_size=BATCH_SIZE)

        # Generate corpus embeddings exactly once.
        embeddings = embedder.encode(loaded.chunks)

        dense_retriever = DenseRetriever(
            loaded.chunks,
            embeddings,
        )
        bm25_retriever = BM25Retriever(loaded.chunks)

        retriever = HybridRetriever(
            dense_retriever,
            bm25_retriever,
            k=DEFAULT_RRF_K,
        )
        encoder = HybridQueryEncoder(embedder)
        model_name = HYBRID_MODEL_NAME
    else:
        embedder = BGEEmbedder(batch_size=BATCH_SIZE)

        # Generate corpus embeddings exactly once.
        embeddings = embedder.encode(loaded.chunks)

        retriever = DenseRetriever(
            loaded.chunks,
            embeddings,
        )
        encoder = embedder
        model_name = embedder.MODEL_NAME

    evaluator = RetrievalEvaluator(
        encoder=encoder,
        retriever=retriever,
        model_name=model_name,
        k_values=K_VALUES,
    )

    report = evaluator.evaluate(loaded.dataset)

    output_path = args.output_path
    output_path.mkdir(parents=True, exist_ok=True)

    report_path = output_path / REPORT_FILENAME
    report_path.write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )

    _print_summary(report, report_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
