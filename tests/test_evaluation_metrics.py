import pytest

from verirag.evaluation.metrics import (
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)


# --- Recall@K --------------------------------------------------------


def test_recall_at_1_when_relevant_is_first():
    assert recall_at_k(["c2"], ["c2", "c1"], 1) == 1.0


def test_recall_at_1_when_relevant_is_second():
    assert recall_at_k(["c2"], ["c1", "c2"], 1) == 0.0


def test_recall_at_3_with_partial_coverage():
    # One of two relevant chunks (c1) appears in the top 3.
    assert (
        recall_at_k(
            ["c1", "c4"],
            ["c1", "c2", "c3", "c4"],
            3,
        )
        == 0.5
    )


def test_recall_at_3_with_full_coverage():
    assert (
        recall_at_k(
            ["c1", "c2"],
            ["c2", "c1", "c3"],
            3,
        )
        == 1.0
    )


def test_recall_at_k_exceeding_result_count_uses_all_results():
    # k=10 but only two results exist; one of two relevant is present.
    assert recall_at_k(["c1", "c3"], ["c3", "c2"], 10) == 0.5


def test_recall_is_zero_when_no_relevant_result_appears():
    assert recall_at_k(["c9"], ["c1", "c2", "c3"], 5) == 0.0


def test_recall_is_zero_for_empty_ranked_list():
    assert recall_at_k(["c1"], [], 5) == 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_recall_at_k_rejects_non_positive_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(["c1"], ["c1"], k)


@pytest.mark.parametrize("k", [1.5, "3", None, True])
def test_recall_at_k_rejects_non_integer_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(["c1"], ["c1"], k)


def test_recall_at_k_rejects_empty_relevant_ids():
    with pytest.raises(ValueError, match="cannot be empty"):
        recall_at_k([], ["c1"], 1)


def test_recall_at_k_rejects_duplicate_relevant_ids():
    with pytest.raises(
        ValueError,
        match="Duplicate relevant chunk IDs",
    ):
        recall_at_k(["c1", "c1"], ["c1"], 1)


def test_recall_at_k_rejects_duplicate_ranked_ids():
    with pytest.raises(
        ValueError,
        match="Duplicate ranked chunk IDs",
    ):
        recall_at_k(["c1"], ["c1", "c1"], 1)


def test_recall_at_k_rejects_blank_chunk_ids():
    with pytest.raises(ValueError, match="non-empty strings"):
        recall_at_k([""], ["c1"], 1)


# --- Reciprocal rank ------------------------------------------------


def test_reciprocal_rank_at_position_1():
    assert reciprocal_rank(["c2"], ["c2", "c1"]) == 1.0


def test_reciprocal_rank_at_position_2():
    assert reciprocal_rank(["c2"], ["c1", "c2", "c3"]) == 0.5


def test_reciprocal_rank_at_position_3():
    assert reciprocal_rank(
        ["c2"],
        ["c1", "c3", "c2"],
    ) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_when_no_relevant_result_appears():
    assert reciprocal_rank(["c9"], ["c1", "c2", "c3"]) == 0.0


def test_reciprocal_rank_is_zero_for_empty_ranked_list():
    assert reciprocal_rank(["c1"], []) == 0.0


def test_reciprocal_rank_uses_first_relevant_result():
    # c4 is relevant and appears at position 2; c2 at position 3 is
    # ignored because reciprocal rank uses the first relevant hit.
    assert reciprocal_rank(
        ["c2", "c4"],
        ["c1", "c4", "c2"],
    ) == 0.5


def test_reciprocal_rank_rejects_empty_relevant_ids():
    with pytest.raises(ValueError, match="cannot be empty"):
        reciprocal_rank([], ["c1"])


def test_reciprocal_rank_rejects_duplicate_relevant_ids():
    with pytest.raises(
        ValueError,
        match="Duplicate relevant chunk IDs",
    ):
        reciprocal_rank(["c1", "c1"], ["c1"])


def test_reciprocal_rank_rejects_duplicate_ranked_ids():
    with pytest.raises(
        ValueError,
        match="Duplicate ranked chunk IDs",
    ):
        reciprocal_rank(["c1"], ["c1", "c1"])


# --- Mean reciprocal rank -------------------------------------------


def test_mrr_averages_multiple_queries():
    relevant_sets = [["c1"], ["c2"], ["c3"]]
    ranked_lists = [
        ["c1"],
        ["c9", "c2"],
        ["c9", "c8", "c3"],
    ]

    # Reciprocal ranks: 1.0, 0.5, 1/3.
    expected = (1.0 + 0.5 + (1 / 3)) / 3

    assert mean_reciprocal_rank(
        relevant_sets,
        ranked_lists,
    ) == pytest.approx(expected)


def test_mrr_includes_zero_reciprocal_rank():
    relevant_sets = [["c1"], ["c2"]]
    ranked_lists = [["c1"], ["c9"]]

    assert mean_reciprocal_rank(
        relevant_sets,
        ranked_lists,
    ) == 0.5


def test_mrr_weights_each_query_equally():
    # Query 1 has five relevant chunks and rank 1; query 2 has one
    # relevant chunk and no hit. The macro average is still 0.5.
    relevant_sets = [
        ["c1", "c2", "c3", "c4", "c5"],
        ["c6"],
    ]
    ranked_lists = [
        ["c1"],
        ["c9"],
    ]

    assert mean_reciprocal_rank(
        relevant_sets,
        ranked_lists,
    ) == 0.5


def test_mrr_with_single_query():
    assert mean_reciprocal_rank(
        [["c2"]],
        [["c1", "c2"]],
    ) == 0.5


def test_mrr_rejects_mismatched_lengths():
    with pytest.raises(
        ValueError,
        match="same number of queries",
    ):
        mean_reciprocal_rank([["c1"]], [])


def test_mrr_rejects_empty_collections():
    with pytest.raises(ValueError, match="At least one query"):
        mean_reciprocal_rank([], [])


def test_mrr_applies_per_query_validation():
    with pytest.raises(ValueError, match="cannot be empty"):
        mean_reciprocal_rank([[]], [["c1"]])


def test_mrr_rejects_duplicate_ids_in_a_query():
    with pytest.raises(
        ValueError,
        match="Duplicate relevant chunk IDs",
    ):
        mean_reciprocal_rank(
            [["c1", "c1"]],
            [["c1"]],
        )
