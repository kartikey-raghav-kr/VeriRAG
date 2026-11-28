"""Retrieval evaluation runner."""

from collections import Counter
from collections.abc import Sequence
from typing import Generic, Protocol, TypeVar

from verirag.evaluation.metrics import (
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from verirag.evaluation.schemas import (
    EvaluationDataset,
    EvaluationQuery,
    EvaluationReport,
    QueryEvaluationResult,
)
from verirag.retrieval.schemas import RetrievalResult

DEFAULT_K_VALUES: tuple[int, ...] = (1, 3, 5)

QueryT = TypeVar("QueryT")


class QueryEncoder(Protocol[QueryT]):
    """Structural type for query preparation."""

    def encode_query(self, query: str) -> QueryT:
        """Return a retriever-specific query representation."""
        ...


class ChunkRetriever(Protocol[QueryT]):
    """Structural type for chunk retrieval."""

    def search(
        self,
        query: QueryT,
        top_k: int,
    ) -> list[RetrievalResult]:
        """Return the top-k ranked retrieval results."""
        ...


class IdentityQueryEncoder:
    """Pass query text through unchanged for lexical retrievers."""

    def encode_query(self, query: str) -> str:
        """Return the raw query string without numerical conversion."""

        return query


def _recall_key(k: int) -> str:
    """Return the metric key for Recall@K."""

    return f"recall@{k}"


def _validate_k_values(k_values: Sequence[int]) -> list[int]:
    """Validate K cutoffs and return a sorted copy."""

    if k_values is None:
        raise ValueError(
            "k_values must be a non-empty sequence of "
            "positive integers."
        )

    try:
        values = list(k_values)
    except TypeError as exc:
        raise ValueError(
            "k_values must be a non-empty sequence of "
            "positive integers."
        ) from exc

    if not values:
        raise ValueError("k_values must not be empty.")

    for k in values:
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError(
                f"k_values must contain only integers; got {k!r}."
            )

        if k <= 0:
            raise ValueError(
                "k_values must contain only positive integers; "
                f"got {k!r}."
            )

    if len(values) != len(set(values)):
        raise ValueError("k_values must not contain duplicates.")

    return sorted(values)


class RetrievalEvaluator(Generic[QueryT]):
    """Evaluate a retriever on an EvaluationDataset.

    The query encoder and retriever are injected; no model is loaded
    or constructed here. Answerable queries are scored; unanswerable
    queries are marked skipped and never invoke the encoder or
    retriever.
    """

    def __init__(
        self,
        *,
        encoder: QueryEncoder[QueryT],
        retriever: ChunkRetriever[QueryT],
        model_name: str,
        k_values: Sequence[int] = DEFAULT_K_VALUES,
    ) -> None:
        if encoder is None:
            raise ValueError("encoder must not be None.")

        if retriever is None:
            raise ValueError("retriever must not be None.")

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                "model_name must be a non-empty string."
            )

        self.encoder = encoder
        self.retriever = retriever
        self.model_name = model_name.strip()
        self.k_values = _validate_k_values(k_values)
        self.max_k = max(self.k_values)

    def evaluate_query(
        self,
        query: EvaluationQuery,
    ) -> QueryEvaluationResult:
        """Evaluate a single query."""

        if not query.is_answerable:
            return QueryEvaluationResult(
                query_id=query.query_id,
                ranked_chunk_ids=[],
                metrics={},
                status="skipped_unanswerable",
            )

        relevant_chunk_ids = query.relevant_chunk_ids

        prepared_query = self.encoder.encode_query(query.question)
        results = self.retriever.search(
            prepared_query,
            top_k=self.max_k,
        )

        ranked_chunk_ids = [
            result.chunk.chunk_id for result in results
        ]

        duplicate_ids = sorted(
            chunk_id
            for chunk_id, count in Counter(
                ranked_chunk_ids
            ).items()
            if count > 1
        )

        if duplicate_ids:
            raise ValueError(
                f"Query '{query.query_id}': duplicate chunk IDs "
                f"in retrieval results: {duplicate_ids}"
            )

        metrics: dict[str, float] = {}

        for k in self.k_values:
            metrics[_recall_key(k)] = recall_at_k(
                relevant_chunk_ids,
                ranked_chunk_ids,
                k,
            )

        metrics["mrr"] = reciprocal_rank(
            relevant_chunk_ids,
            ranked_chunk_ids,
        )

        return QueryEvaluationResult(
            query_id=query.query_id,
            ranked_chunk_ids=ranked_chunk_ids,
            metrics=metrics,
            status="evaluated",
        )

    def evaluate(
        self,
        dataset: EvaluationDataset,
    ) -> EvaluationReport:
        """Evaluate every query and return a validated report."""

        query_results: list[QueryEvaluationResult] = []
        relevant_sets: list[Sequence[str]] = []
        ranked_lists: list[Sequence[str]] = []

        for query in dataset.queries:
            result = self.evaluate_query(query)
            query_results.append(result)

            if result.status == "evaluated":
                relevant_sets.append(query.relevant_chunk_ids)
                ranked_lists.append(result.ranked_chunk_ids)

        evaluated_queries = len(relevant_sets)
        skipped_queries = len(query_results) - evaluated_queries

        metrics = self._aggregate_metrics(
            query_results=query_results,
            evaluated_queries=evaluated_queries,
            relevant_sets=relevant_sets,
            ranked_lists=ranked_lists,
        )

        return EvaluationReport(
            dataset_id=dataset.dataset_id,
            dataset_version=dataset.version,
            model_name=self.model_name,
            k_values=list(self.k_values),
            evaluated_queries=evaluated_queries,
            skipped_queries=skipped_queries,
            metrics=metrics,
            query_results=query_results,
        )

    def _aggregate_metrics(
        self,
        *,
        query_results: list[QueryEvaluationResult],
        evaluated_queries: int,
        relevant_sets: list[Sequence[str]],
        ranked_lists: list[Sequence[str]],
    ) -> dict[str, float]:
        """Macro-average metrics over evaluated queries only."""

        if evaluated_queries == 0:
            return {}

        evaluated_results = [
            result
            for result in query_results
            if result.status == "evaluated"
        ]

        metrics: dict[str, float] = {}

        for k in self.k_values:
            key = _recall_key(k)
            metrics[key] = (
                sum(
                    result.metrics[key]
                    for result in evaluated_results
                )
                / evaluated_queries
            )

        metrics["mrr"] = mean_reciprocal_rank(
            relevant_sets,
            ranked_lists,
        )

        return metrics
