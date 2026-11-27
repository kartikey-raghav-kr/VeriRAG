"""Pure retrieval evaluation metrics: Recall@K and Mean Reciprocal Rank."""

from collections.abc import Sequence


def _validate_k(k: int) -> None:
    """Reject non-integer, boolean, zero, and negative cutoffs."""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")


def _validate_chunk_ids(
    chunk_ids: Sequence[str],
    label: str,
    *,
    allow_empty: bool = False,
) -> None:
    """Validate chunk ID lists without mutating them."""

    if not chunk_ids:
        if allow_empty:
            return

        raise ValueError(
            f"{label.capitalize()} chunk IDs cannot be empty."
        )

    for chunk_id in chunk_ids:
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"{label.capitalize()} chunk IDs must contain "
                "non-empty strings."
            )

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            f"Duplicate {label} chunk IDs are not allowed."
        )


def recall_at_k(
    relevant_chunk_ids: Sequence[str],
    ranked_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """Return the fraction of relevant chunks found in the top k results.

    Recall@K is the number of relevant chunks retrieved in the first k
    positions divided by the total number of relevant chunks.
    """

    _validate_k(k)
    _validate_chunk_ids(relevant_chunk_ids, "relevant")
    _validate_chunk_ids(
        ranked_chunk_ids,
        "ranked",
        allow_empty=True,
    )

    relevant = set(relevant_chunk_ids)
    retrieved = set(ranked_chunk_ids[:k])

    return len(relevant & retrieved) / len(relevant)


def reciprocal_rank(
    relevant_chunk_ids: Sequence[str],
    ranked_chunk_ids: Sequence[str],
) -> float:
    """Return 1 / rank of the first relevant result, or 0.0 if absent."""

    _validate_chunk_ids(relevant_chunk_ids, "relevant")
    _validate_chunk_ids(
        ranked_chunk_ids,
        "ranked",
        allow_empty=True,
    )

    relevant = set(relevant_chunk_ids)

    for position, chunk_id in enumerate(
        ranked_chunk_ids,
        start=1,
    ):
        if chunk_id in relevant:
            return 1.0 / position

    return 0.0


def mean_reciprocal_rank(
    relevant_sets: Sequence[Sequence[str]],
    ranked_lists: Sequence[Sequence[str]],
) -> float:
    """Return the macro-averaged reciprocal rank across queries.

    Every query contributes equally, regardless of how many relevant
    chunks its gold set contains.
    """

    if len(relevant_sets) != len(ranked_lists):
        raise ValueError(
            "relevant_sets and ranked_lists must contain the same "
            "number of queries."
        )

    if not relevant_sets:
        raise ValueError("At least one query is required.")

    total = sum(
        reciprocal_rank(relevant, ranked)
        for relevant, ranked in zip(
            relevant_sets,
            ranked_lists,
            strict=True,
        )
    )

    return total / len(relevant_sets)
