from dataclasses import FrozenInstanceError

import pytest

from verirag.generation import (
    Answer,
    ClaimVerificationCandidate,
    SourceCitation,
    VerifiedAnswer,
    assemble_context,
    verify_claims,
)
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord


def make_chunk(chunk_id="c1", page_number=1):
    return ChunkRecord(
        document_id="doc1",
        filename="paper.pdf",
        page_number=page_number,
        chunk_id=chunk_id,
        text=f"chunk {chunk_id}",
    )


def make_context(count=3):
    results = [
        RetrievalResult(
            chunk=make_chunk(
                chunk_id=f"c{index}",
                page_number=index,
            ),
            score=1.0,
        )
        for index in range(1, count + 1)
    ]
    return assemble_context(results)


def make_answer(context, citation_ids=("S1", "S2")):
    citations = tuple(
        passage.citation
        for passage in context.passages
        if passage.source_id in citation_ids
    )
    return Answer(
        answer="answer text",
        status="answered",
        citations=citations,
    )


class FakeVerifier:
    def __init__(self, candidate=None, candidates=None):
        self.candidate = candidate
        self.candidates = list(candidates or [])
        self.calls = []

    def verify(self, claim, passages):
        self.calls.append((claim, passages))

        if self.candidates:
            return self.candidates.pop(0)

        return self.candidate


def supported(citation_ids=("S1",)):
    return ClaimVerificationCandidate(
        status="supported",
        citation_ids=citation_ids,
    )


def test_multiple_claims_verified_in_order():
    context = make_context()
    answer = make_answer(context)
    verifier = FakeVerifier(supported())

    result = verify_claims(
        answer,
        [" first claim ", "second claim"],
        context,
        verifier,
    )

    assert isinstance(result, VerifiedAnswer)
    assert result.answer is answer
    assert [v.claim for v in result.verifications] == [
        "first claim",
        "second claim",
    ]
    assert len(verifier.calls) == 2
    assert verifier.calls[0][0] == "first claim"
    assert verifier.calls[1][0] == "second claim"


def test_verifier_called_once_per_claim():
    context = make_context()
    answer = make_answer(context)
    verifier = FakeVerifier(supported())

    verify_claims(answer, ["a", "b", "c"], context, verifier)

    assert len(verifier.calls) == 3


def test_each_claim_receives_only_passages_cited_by_answer():
    context = make_context(count=3)
    answer = make_answer(context, citation_ids=("S1", "S2"))
    verifier = FakeVerifier(supported(()))

    verify_claims(answer, ["claim"], context, verifier)

    passages = verifier.calls[0][1]
    source_ids = {p.source_id for p in passages}

    assert source_ids == {"S1", "S2"}
    assert "S3" not in source_ids
    assert len(passages) == 2


def test_supported_unsupported_uncertain_statuses_preserved():
    context = make_context()
    answer = make_answer(context, citation_ids=("S1",))
    verifier = FakeVerifier(
        candidates=[
            ClaimVerificationCandidate(
                status="supported",
                citation_ids=("S1",),
            ),
            ClaimVerificationCandidate(
                status="unsupported",
                citation_ids=(),
            ),
            ClaimVerificationCandidate(
                status="uncertain",
                citation_ids=("S1",),
            ),
        ]
    )

    result = verify_claims(
        answer,
        ["a", "b", "c"],
        context,
        verifier,
    )

    assert [v.status for v in result.verifications] == [
        "supported",
        "unsupported",
        "uncertain",
    ]


def test_citation_resolution_to_canonical_source_citations():
    context = make_context(count=2)
    answer = make_answer(context, citation_ids=("S1", "S2"))
    verifier = FakeVerifier(
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=("S2", "S1"),
        ),
    )

    result = verify_claims(answer, ["claim"], context, verifier)
    citations = result.verifications[0].citations

    assert [c.source_id for c in citations] == ["S2", "S1"]
    assert citations[0] is context.passages[1].citation
    assert citations[1] is context.passages[0].citation


def test_unknown_source_id_rejected():
    context = make_context()
    answer = make_answer(context, citation_ids=("S1",))
    verifier = FakeVerifier(
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=("S99",),
        ),
    )

    with pytest.raises(ValueError, match="Unknown or unauthorized"):
        verify_claims(answer, ["claim"], context, verifier)


def test_unauthorized_source_id_rejected():
    context = make_context(count=3)
    answer = make_answer(context, citation_ids=("S1", "S2"))
    verifier = FakeVerifier(
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=("S3",),
        ),
    )

    with pytest.raises(ValueError, match="Unknown or unauthorized"):
        verify_claims(answer, ["claim"], context, verifier)


def test_duplicate_citation_ids_rejected():
    context = make_context()
    answer = make_answer(context, citation_ids=("S1",))
    verifier = FakeVerifier(
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=("S1", "S1"),
        ),
    )

    with pytest.raises(ValueError, match="Duplicate citation ID"):
        verify_claims(answer, ["claim"], context, verifier)


@pytest.mark.parametrize(
    "claims",
    [[], [""], ["   "], [1], ["ok", ""], "claim", None],
)
def test_empty_or_invalid_claims_rejected(claims):
    context = make_context()
    answer = make_answer(context, citation_ids=("S1",))
    verifier = FakeVerifier(supported())

    with pytest.raises(ValueError, match="claims"):
        verify_claims(answer, claims, context, verifier)

    assert verifier.calls == []


def test_invalid_answer_status_rejected():
    context = make_context()
    answer = Answer(
        answer="x",
        status="insufficient_evidence",
        citations=(),
    )
    verifier = FakeVerifier(supported())

    with pytest.raises(ValueError, match="answer.status"):
        verify_claims(answer, ["claim"], context, verifier)

    assert verifier.calls == []


def test_invalid_answer_type_rejected():
    context = make_context()
    verifier = FakeVerifier(supported())

    with pytest.raises(ValueError, match="Answer"):
        verify_claims("not an answer", ["claim"], context, verifier)

    assert verifier.calls == []


def test_malformed_verifier_output_rejected():
    context = make_context()
    answer = make_answer(context, citation_ids=("S1",))
    malformed = [
        None,
        "supported",
        object(),
        ClaimVerificationCandidate(
            status="unknown",
            citation_ids=(),
        ),
        ClaimVerificationCandidate(
            status="supported",
            citation_ids="S1",
        ),
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=["S1"],
        ),
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=None,
        ),
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=("S1", 1),
        ),
        ClaimVerificationCandidate(
            status="supported",
            citation_ids=("S1", ""),
        ),
    ]

    for candidate in malformed:
        verifier = FakeVerifier(candidate)
        with pytest.raises(ValueError):
            verify_claims(answer, ["claim"], context, verifier)


def test_invalid_context_rejected():
    answer = make_answer(make_context(), citation_ids=("S1",))
    verifier = FakeVerifier(supported())

    with pytest.raises(ValueError, match="context"):
        verify_claims(answer, ["claim"], "not context", verifier)

    assert verifier.calls == []


def test_verifier_must_not_be_none():
    context = make_context()
    answer = make_answer(context, citation_ids=("S1",))

    with pytest.raises(ValueError, match="verifier"):
        verify_claims(answer, ["claim"], context, None)


def test_original_answer_unchanged_and_immutable():
    context = make_context(count=2)
    answer = make_answer(context, citation_ids=("S1", "S2"))
    original_citations = answer.citations
    original_answer_text = answer.answer
    original_status = answer.status
    verifier = FakeVerifier(
        ClaimVerificationCandidate(
            status="unsupported",
            citation_ids=("S1",),
        ),
    )

    result = verify_claims(answer, ["claim"], context, verifier)

    assert result.answer is answer
    assert answer.answer == original_answer_text
    assert answer.status == original_status
    assert answer.citations == original_citations
    assert answer.citations[0].filename == "paper.pdf"

    with pytest.raises(FrozenInstanceError):
        answer.status = "unknown"

    with pytest.raises(FrozenInstanceError):
        result.verifications[0].status = "supported"

    with pytest.raises(FrozenInstanceError):
        answer.citations[0].filename = "changed.pdf"


def test_answer_with_unknown_citation_id_rejected():
    context = make_context(count=2)
    answer = Answer(
        answer="x",
        status="answered",
        citations=(
            SourceCitation(
                source_id="S99",
                chunk_id="c99",
                document_id="doc1",
                filename="paper.pdf",
                page_number=99,
            ),
        ),
    )
    verifier = FakeVerifier(supported(()))

    with pytest.raises(ValueError, match="Unknown or unauthorized.*S99"):
        verify_claims(answer, ["claim"], context, verifier)

    assert verifier.calls == []


def test_answer_with_empty_citations_rejected():
    context = make_context()
    answer = Answer(
        answer="x",
        status="answered",
        citations=(),
    )
    verifier = FakeVerifier(supported(()))

    with pytest.raises(ValueError, match="citations must not be empty"):
        verify_claims(answer, ["claim"], context, verifier)

    assert verifier.calls == []


def test_malformed_unhashable_status_rejected():
    context = make_context()
    answer = make_answer(context, citation_ids=("S1",))
    verifier = FakeVerifier(
        ClaimVerificationCandidate(
            status=["supported"],
            citation_ids=("S1",),
        ),
    )

    with pytest.raises(ValueError, match="status.*string"):
        verify_claims(answer, ["claim"], context, verifier)
