import math

import pytest

from verirag.retrieval.bm25 import BM25Retriever
from verirag.retrieval.dense import DenseRetriever
from verirag.retrieval.hybrid import (
    DEFAULT_RRF_K,
    HybridQuery,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord, EmbeddingRecord

DIM = DenseRetriever.EMBEDDING_DIMENSION


def make_chunk(chunk_id, text=None, page_number=1):
    return ChunkRecord(
        document_id="doc",
        filename="test.pdf",
        page_number=page_number,
        chunk_id=chunk_id,
        text=text if text is not None else f"text {chunk_id}",
    )


def make_result(chunk_id, score=1.0, text=None):
    return RetrievalResult(
        chunk=make_chunk(chunk_id, text=text),
        score=score,
    )


def make_vector(position=0):
    vector = [0.0] * DIM
    vector[position] = 1.0
    return vector


def make_dense_retriever(chunks):
    embeddings = [
        EmbeddingRecord(
            chunk_id=chunk.chunk_id,
            vector=make_vector(index % DIM),
        )
        for index, chunk in enumerate(chunks)
    ]
    return DenseRetriever(chunks, embeddings)


# --- Pure RRF --------------------------------------------------------


def test_rrf_formula_and_ranking():
    a = make_result("a")
    b = make_result("b")
    c = make_result("c")

    results = reciprocal_rank_fusion(
        [[a, b], [a, c]],
        k=60,
    )

    assert [r.chunk.chunk_id for r in results] == ["a", "b", "c"]
    assert results[0].score == pytest.approx(2 / 61)
    assert results[1].score == pytest.approx(1 / 62)
    assert results[2].score == pytest.approx(1 / 62)


def test_default_k_is_60():
    assert DEFAULT_RRF_K == 60
    result = reciprocal_rank_fusion([[make_result("a")]])[0]
    assert result.score == pytest.approx(1 / 61)


def test_configurable_k():
    a = make_result("a")
    assert reciprocal_rank_fusion(
        [[a], [a]],
        k=1,
    )[0].score == pytest.approx(1.0)

    assert reciprocal_rank_fusion(
        [[a], [a]],
        k=0,
    )[0].score == pytest.approx(2.0)


def test_ignores_raw_scores_uses_ranks_only():
    a = make_result("a", score=999.0)
    b = make_result("b", score=0.0001)

    results = reciprocal_rank_fusion([[a, b]], k=60)

    assert results[0].score == pytest.approx(1 / 61)
    assert results[1].score == pytest.approx(1 / 62)


def test_duplicate_chunks_are_deduplicated():
    a1 = make_result("a", score=10.0, text="same")
    a2 = make_result("a", score=-5.0, text="same")
    b = make_result("b")

    results = reciprocal_rank_fusion([[a1, b], [a2]])

    ids = [r.chunk.chunk_id for r in results]
    assert ids.count("a") == 1
    assert len(results) == 2

    a_result = next(r for r in results if r.chunk.chunk_id == "a")
    assert a_result.score == pytest.approx((1 / 61) + (1 / 61))


def test_chunks_in_only_one_list_are_included():
    a = make_result("a")
    b = make_result("b")

    results = reciprocal_rank_fusion([[a], [b]])

    assert {r.chunk.chunk_id for r in results} == {"a", "b"}
    assert all(r.score == pytest.approx(1 / 61) for r in results)


def test_unique_chunks_preserved():
    results = reciprocal_rank_fusion(
        [
            [make_result("a"), make_result("b")],
            [make_result("c"), make_result("d")],
        ]
    )

    assert {r.chunk.chunk_id for r in results} == {"a", "b", "c", "d"}


def test_empty_results():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert reciprocal_rank_fusion([[], [make_result("a")]])[0].chunk.chunk_id == "a"


def test_deterministic_ordering_tie_break_by_chunk_id():
    a = make_result("a")
    b = make_result("b")

    results = reciprocal_rank_fusion([[a], [b]])

    assert [r.chunk.chunk_id for r in results] == ["a", "b"]

    reversed_results = reciprocal_rank_fusion([[b], [a]])
    assert [r.chunk.chunk_id for r in reversed_results] == ["a", "b"]


def test_descending_fused_score_order():
    a = make_result("a")
    b = make_result("b")

    results = reciprocal_rank_fusion([[a, b], [a]], k=60)

    assert results[0].chunk.chunk_id == "a"
    assert results[0].score >= results[1].score


def test_original_chunk_preserved():
    chunk = make_chunk("c1", text="hello", page_number=9)
    result = RetrievalResult(chunk=chunk, score=123.0)

    out = reciprocal_rank_fusion([[result]])[0]

    assert out.chunk is chunk
    assert out.chunk.document_id == "doc"
    assert out.chunk.filename == "test.pdf"
    assert out.chunk.page_number == 9
    assert out.chunk.chunk_id == "c1"
    assert out.chunk.text == "hello"
    assert type(out) is RetrievalResult


def test_top_k_truncation():
    results = reciprocal_rank_fusion(
        [[make_result("a"), make_result("b"), make_result("c")]],
        top_k=2,
    )

    assert len(results) == 2


# --- Validation ------------------------------------------------------


@pytest.mark.parametrize("k", [-1, 1.5, True, "60", None])
def test_invalid_rrf_k_rejected(k):
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([], k=k)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_invalid_top_k_rejected(top_k):
    if top_k is None:
        # top_k=None means no truncation in reciprocal_rank_fusion
        reciprocal_rank_fusion([], top_k=top_k)
        return

    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion([], top_k=top_k)


def test_duplicate_in_single_list_rejected():
    a = make_result("a")
    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        reciprocal_rank_fusion([[a, a]])


def test_invalid_result_type_rejected():
    with pytest.raises(ValueError, match="RetrievalResult"):
        reciprocal_rank_fusion([["not a result"]])


def test_ranked_lists_none_rejected():
    with pytest.raises(ValueError, match="ranked_lists"):
        reciprocal_rank_fusion(None)


# --- HybridRetriever -------------------------------------------------


def test_hybrid_combines_dense_and_bm25():
    chunks = [
        make_chunk("a", text="machine learning"),
        make_chunk("b", text="unrelated words"),
    ]
    dense = make_dense_retriever(chunks)
    bm25 = BM25Retriever(chunks)
    hybrid = HybridRetriever(dense, bm25, k=60)

    results = hybrid.search(
        HybridQuery(
            query_text="machine learning",
            query_vector=make_vector(0),
        ),
        top_k=5,
    )

    assert results
    assert all(type(r) is RetrievalResult for r in results)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_hybrid_deduplicates_chunk_id():
    chunks = [make_chunk("a", text="machine learning")]
    dense = make_dense_retriever(chunks)
    bm25 = BM25Retriever(chunks)

    results = HybridRetriever(dense, bm25).search(
        HybridQuery(
            query_text="machine learning",
            query_vector=make_vector(0),
        ),
        top_k=5,
    )

    ids = [r.chunk.chunk_id for r in results]
    assert ids.count("a") == 1


def test_hybrid_chunk_in_one_retriever_only():
    chunks = [
        make_chunk("lexical", text="machine learning"),
        make_chunk("dense", text="zzzz"),
    ]
    dense = make_dense_retriever(chunks)
    bm25 = BM25Retriever(chunks)

    results = HybridRetriever(dense, bm25).search(
        HybridQuery(
            query_text="machine learning",
            query_vector=make_vector(1),
        ),
        top_k=10,
    )

    assert "lexical" in {r.chunk.chunk_id for r in results}


def test_hybrid_empty_bm25_results():
    chunks = [make_chunk("a", text="machine learning")]
    dense = make_dense_retriever(chunks)
    bm25 = BM25Retriever(chunks)

    results = HybridRetriever(dense, bm25).search(
        HybridQuery(
            query_text="zzzzzz",
            query_vector=make_vector(0),
        ),
        top_k=5,
    )

    assert results  # dense still contributes


def test_hybrid_both_empty():
    chunks = [make_chunk("a", text="machine learning")]
    dense = DenseRetriever([], [])
    bm25 = BM25Retriever(chunks)

    results = HybridRetriever(dense, bm25).search(
        HybridQuery(
            query_text="zzzzzz",
            query_vector=make_vector(0),
        ),
        top_k=5,
    )

    assert results == []


def test_hybrid_top_k():
    chunks = [
        make_chunk("a", text="machine learning"),
        make_chunk("b", text="machine learning"),
    ]
    dense = make_dense_retriever(chunks)
    bm25 = BM25Retriever(chunks)

    results = HybridRetriever(dense, bm25).search(
        HybridQuery(
            query_text="machine learning",
            query_vector=make_vector(0),
        ),
        top_k=1,
    )

    assert len(results) == 1


def test_hybrid_preserves_chunk_metadata():
    chunk = make_chunk("c1", text="machine learning", page_number=4)
    dense = make_dense_retriever([chunk])
    bm25 = BM25Retriever([chunk])

    result = HybridRetriever(dense, bm25).search(
        HybridQuery(
            query_text="machine learning",
            query_vector=make_vector(0),
        ),
        top_k=1,
    )[0]

    assert result.chunk is chunk
    assert result.chunk.page_number == 4


def test_hybrid_default_k():
    chunk = make_chunk("a", text="machine learning")
    dense = make_dense_retriever([chunk])
    bm25 = BM25Retriever([chunk])

    result = HybridRetriever(dense, bm25).search(
        HybridQuery(
            query_text="machine learning",
            query_vector=make_vector(0),
        ),
        top_k=1,
    )[0]

    # present in both lists at rank 1
    assert result.score == pytest.approx(2 / (DEFAULT_RRF_K + 1))


def test_hybrid_invalid_constructor_args():
    chunk = make_chunk("a", text="x")
    dense = make_dense_retriever([chunk])
    bm25 = BM25Retriever([chunk])

    with pytest.raises(ValueError, match="dense_retriever"):
        HybridRetriever(None, bm25)

    with pytest.raises(ValueError, match="bm25_retriever"):
        HybridRetriever(dense, None)

    with pytest.raises(ValueError, match="k"):
        HybridRetriever(dense, bm25, k=-1)

    with pytest.raises(ValueError, match="k"):
        HybridRetriever(dense, bm25, k=1.5)


def test_hybrid_invalid_query():
    chunk = make_chunk("a", text="machine learning")
    dense = make_dense_retriever([chunk])
    bm25 = BM25Retriever([chunk])
    hybrid = HybridRetriever(dense, bm25)

    good = HybridQuery(query_text="x", query_vector=make_vector(0))

    with pytest.raises(ValueError, match="query"):
        hybrid.search(None)

    with pytest.raises(ValueError, match="HybridQuery"):
        hybrid.search("not a hybrid query")

    with pytest.raises(ValueError, match="query_text"):
        hybrid.search(HybridQuery(query_text=123, query_vector=make_vector(0)))

    with pytest.raises(ValueError, match="query_vector"):
        hybrid.search(HybridQuery(query_text="x", query_vector=None))

    with pytest.raises(ValueError, match="dimensions"):
        hybrid.search(HybridQuery(query_text="x", query_vector=[1.0, 2.0]))

    with pytest.raises(ValueError, match="finite"):
        hybrid.search(
            HybridQuery(
                query_text="x",
                query_vector=[math.nan] * DIM,
            )
        )

    with pytest.raises(ValueError, match="zero vector"):
        hybrid.search(
            HybridQuery(query_text="x", query_vector=[0.0] * DIM)
        )

    # invalid top_k
    with pytest.raises(ValueError, match="top_k"):
        hybrid.search(good, top_k=0)

    with pytest.raises(ValueError, match="top_k"):
        hybrid.search(good, top_k=-1)
