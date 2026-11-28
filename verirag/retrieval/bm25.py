"""BM25 keyword retrieval baseline."""

import math
import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord

_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


def tokenize(text: str) -> list[str]:
    """Split text into deterministic, case-insensitive word tokens."""

    return _TOKEN_PATTERN.findall(text.lower())


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


class BM25Retriever:
    """Retrieve chunks with BM25Okapi lexical scoring."""

    def __init__(
        self,
        chunks: Sequence[ChunkRecord],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ):
        if chunks is None:
            raise ValueError("chunks must not be None.")

        if isinstance(chunks, (str, bytes)):
            raise ValueError("chunks must be a sequence of ChunkRecord.")

        if not chunks:
            raise ValueError("chunks must contain at least one chunk.")

        if not _is_finite_number(k1) or k1 < 0:
            raise ValueError("k1 must be a finite number >= 0.")

        if not _is_finite_number(b) or not 0.0 <= float(b) <= 1.0:
            raise ValueError("b must be a finite number between 0 and 1.")

        self.k1 = float(k1)
        self.b = float(b)

        self._chunks: list[ChunkRecord] = list(chunks)

        seen_ids: set[str] = set()

        for chunk in self._chunks:
            if not isinstance(chunk, ChunkRecord):
                raise ValueError(
                    "chunks must contain only ChunkRecord objects."
                )

            if chunk.chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            seen_ids.add(chunk.chunk_id)

        self._tokenized_corpus = [
            tokenize(chunk.text) for chunk in self._chunks
        ]

        if any(self._tokenized_corpus):
            self._bm25: BM25Okapi | None = BM25Okapi(
                self._tokenized_corpus,
                k1=self.k1,
                b=self.b,
            )
        else:
            # BM25Okapi cannot build an IDF table without any tokens.
            self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Return top-k chunks ranked by descending BM25 score."""

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be a positive integer.")

        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if not isinstance(query, str):
            raise ValueError("query must be a string.")

        if not query.strip():
            return []

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        if self._bm25 is None:
            return []

        scores = self._bm25.get_scores(query_tokens)

        ordered_indices = sorted(
            range(len(self._chunks)),
            key=lambda index: (-float(scores[index]), index),
        )

        query_terms = set(query_tokens)
        results: list[RetrievalResult] = []

        for index in ordered_indices:
            score = float(scores[index])

            if not math.isfinite(score):
                continue

            # Keep chunks with at least one matching query term. BM25Okapi
            # can assign a zero or negative score to a matching term in
            # small corpora, so score sign is not used to filter matches.
            if not (
                query_terms & set(self._tokenized_corpus[index])
            ):
                continue

            results.append(
                RetrievalResult(
                    chunk=self._chunks[index],
                    score=score,
                )
            )

            if len(results) >= top_k:
                break

        return results
