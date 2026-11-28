"""Assemble retrieval results into compact, citation-ready context."""

import math
from collections.abc import Sequence

from verirag.generation.schemas import (
    AssembledContext,
    ContextPassage,
    SourceCitation,
)
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord

CONTEXT_SEPARATOR = "\n\n"


def _validate_limit(
    name: str,
    value: int | None,
) -> int | None:
    """Validate an optional positive integer limit."""

    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a positive integer or None.")

    if value <= 0:
        raise ValueError(f"{name} must be a positive integer or None.")

    return value


def _validate_results(
    results: Sequence[RetrievalResult],
) -> list[RetrievalResult]:
    """Validate retrieval results without altering them."""

    if results is None:
        raise ValueError("results must not be None.")

    if isinstance(results, (str, bytes)) or not isinstance(
        results,
        Sequence,
    ):
        raise ValueError(
            "results must be a sequence of RetrievalResult."
        )

    validated: list[RetrievalResult] = []

    for result in results:
        if not isinstance(result, RetrievalResult):
            raise ValueError(
                "results must contain only RetrievalResult objects."
            )

        chunk = result.chunk

        if not isinstance(chunk, ChunkRecord):
            raise ValueError("result.chunk must be a ChunkRecord.")

        if not chunk.chunk_id:
            raise ValueError("chunk.chunk_id cannot be empty.")

        if not chunk.document_id:
            raise ValueError("chunk.document_id cannot be empty.")

        if not chunk.filename:
            raise ValueError("chunk.filename cannot be empty.")

        if chunk.page_number < 1:
            raise ValueError("chunk.page_number must be >= 1.")

        if not chunk.text.strip():
            raise ValueError("chunk.text cannot be empty.")

        score = result.score

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            raise ValueError("result.score must be a finite number.")

        validated.append(result)

    return validated


def _render_passage(
    source_id: str,
    *,
    chunk_id: str,
    document_id: str,
    filename: str,
    page_number: int,
    text: str,
) -> str:
    """Render one complete, readable, citation-labelled passage."""

    return (
        f"[{source_id}] "
        f"filename: {filename} | "
        f"document_id: {document_id} | "
        f"page: {page_number} | "
        f"chunk_id: {chunk_id}\n"
        f"{text}"
    )


def assemble_context(
    results: Sequence[RetrievalResult],
    *,
    max_passages: int | None = None,
    max_context_chars: int | None = None,
) -> AssembledContext:
    """Assemble existing retrieval results into ordered citation context.

    Retrieval order is preserved. Duplicate chunk IDs are removed keeping
    the first occurrence. Source IDs S1, S2, ... are assigned in retained
    order. Individual chunk text is never truncated. Optional limits stop
    before adding another complete passage and set `truncated`.
    """

    max_passages = _validate_limit("max_passages", max_passages)
    max_context_chars = _validate_limit(
        "max_context_chars",
        max_context_chars,
    )

    validated = _validate_results(results)

    deduplicated: list[RetrievalResult] = []
    original_ranks: dict[str, int] = {}
    seen_chunk_ids: set[str] = set()

    for original_rank, result in enumerate(
        validated,
        start=1,
    ):
        chunk_id = result.chunk.chunk_id

        if chunk_id in seen_chunk_ids:
            continue

        seen_chunk_ids.add(chunk_id)
        deduplicated.append(result)
        original_ranks[chunk_id] = original_rank

    truncated = False

    if (
        max_passages is not None
        and len(deduplicated) > max_passages
    ):
        truncated = True
        deduplicated = deduplicated[:max_passages]

    passages: list[ContextPassage] = []
    rendered_text = ""

    for result in deduplicated:
        original_rank = original_ranks[result.chunk.chunk_id]
        source_id = f"S{len(passages) + 1}"
        chunk = result.chunk

        block = _render_passage(
            source_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
            text=chunk.text,
        )

        candidate = (
            block
            if not rendered_text
            else rendered_text + CONTEXT_SEPARATOR + block
        )

        if (
            max_context_chars is not None
            and len(candidate) > max_context_chars
        ):
            truncated = True
            break

        citation = SourceCitation(
            source_id=source_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
        )

        passages.append(
            ContextPassage(
                source_id=source_id,
                rank=original_rank,
                score=float(result.score),
                chunk=chunk,
                citation=citation,
            )
        )

        rendered_text = candidate

    if max_context_chars is not None and len(passages) < len(deduplicated):
        truncated = True

    has_evidence = len(passages) > 0

    return AssembledContext(
        passages=tuple(passages),
        rendered_text=rendered_text,
        has_evidence=has_evidence,
        truncated=truncated,
    )
