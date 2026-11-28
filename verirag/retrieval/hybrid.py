"""Reciprocal Rank Fusion over dense and BM25 retrieval."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from verirag.retrieval.bm25 import BM25Retriever
from verirag.retrieval.dense import DenseRetriever
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord

DEFAULT_RRF_K = 60


@dataclass(frozen=True)
class HybridQuery:
    """Query representations required by both base retrievers."""

    query_text: str
    query_vector: list[float]


def _validate_rrf_k(k: int) -> int:
    """Validate the RRF constant."""

    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer.")

    return k


def _validate_top_k(top_k: int) -> int:
    """Validate the output cutoff."""

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be a positive integer.")

    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    return top_k


def _validate_query_vector(query_vector: object) -> list[float]:
    """Validate dense query vector shape and values."""

    if query_vector is None:
        raise ValueError("query_vector must not be None.")

    if isinstance(query_vector, (str, bytes)) or not isinstance(
        query_vector,
        Sequence,
    ):
        raise ValueError(
            "query_vector must be a sequence of finite numbers."
        )

    if len(query_vector) != DenseRetriever.EMBEDDING_DIMENSION:
        raise ValueError(
            "query_vector must have "
            f"{DenseRetriever.EMBEDDING_DIMENSION} dimensions."
        )

    values: list[float] = []

    for value in query_vector:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(
                "query_vector must contain only finite numbers."
            )

        values.append(float(value))

    if all(value == 0.0 for value in values):
        raise ValueError("query_vector cannot be a zero vector.")

    return values


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievalResult]],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
) -> list[RetrievalResult]:
    """Fuse ranked lists with Reciprocal Rank Fusion.

    RRF(d) = sum(1 / (k + rank(d))), with 1-based ranks. Only ranks are
    used; raw dense and BM25 scores are ignored. Chunks are deduplicated
    by chunk_id. Deterministic tie-breaking uses ascending chunk_id.
    """

    k = _validate_rrf_k(k)

    if top_k is not None:
        top_k = _validate_top_k(top_k)

    if ranked_lists is None:
        raise ValueError("ranked_lists must not be None.")

    fused: dict[str, tuple[float, ChunkRecord]] = {}

    for ranked_list in ranked_lists:
        seen_in_list: set[str] = set()

        for rank, result in enumerate(ranked_list, start=1):
            if not isinstance(result, RetrievalResult):
                raise ValueError(
                    "ranked_lists must contain RetrievalResult objects."
                )

            chunk = result.chunk

            if not isinstance(chunk, ChunkRecord):
                raise ValueError("result.chunk must be a ChunkRecord.")

            chunk_id = chunk.chunk_id

            if not chunk_id:
                raise ValueError("chunk_id cannot be empty.")

            if chunk_id in seen_in_list:
                raise ValueError(
                    f"Duplicate chunk ID in one ranked list: {chunk_id}"
                )

            seen_in_list.add(chunk_id)

            contribution = 1.0 / (k + rank)

            if chunk_id in fused:
                previous_score, previous_chunk = fused[chunk_id]
                fused[chunk_id] = (
                    previous_score + contribution,
                    previous_chunk,
                )
            else:
                fused[chunk_id] = (contribution, chunk)

    ordered = sorted(
        fused.items(),
        key=lambda item: (-item[1][0], item[0]),
    )

    if top_k is not None:
        ordered = ordered[:top_k]

    return [
        RetrievalResult(chunk=chunk, score=score)
        for chunk_id, (score, chunk) in ordered
    ]


class HybridRetriever:
    """Combine DenseRetriever and BM25Retriever with RRF."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        *,
        k: int = DEFAULT_RRF_K,
    ):
        if dense_retriever is None:
            raise ValueError("dense_retriever must not be None.")

        if bm25_retriever is None:
            raise ValueError("bm25_retriever must not be None.")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.k = _validate_rrf_k(k)

    def search(
        self,
        query: HybridQuery,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Return top-k chunks by fused RRF score."""

        top_k = _validate_top_k(top_k)

        if query is None:
            raise ValueError("query must not be None.")

        if not isinstance(query, HybridQuery):
            raise ValueError("query must be a HybridQuery.")

        if not isinstance(query.query_text, str):
            raise ValueError("query_text must be a string.")

        query_vector = _validate_query_vector(query.query_vector)

        dense_results = self.dense_retriever.search(
            query_vector,
            top_k=top_k,
        )

        bm25_results = self.bm25_retriever.search(
            query.query_text,
            top_k=top_k,
        )

        return reciprocal_rank_fusion(
            [dense_results, bm25_results],
            k=self.k,
            top_k=top_k,
        )
