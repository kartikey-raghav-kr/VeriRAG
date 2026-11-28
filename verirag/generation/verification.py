"""Claim-level citation verification coordination."""

from collections.abc import Sequence

from verirag.generation.schemas import (
    Answer,
    AssembledContext,
    ClaimVerification,
    ClaimVerificationCandidate,
    ClaimVerifier,
    ContextPassage,
    SourceCitation,
    VerifiedAnswer,
)

_VERIFICATION_STATUSES = {
    "supported",
    "unsupported",
    "uncertain",
}


def _validate_answer(answer: Answer) -> Answer:
    """Require an answered Answer."""

    if not isinstance(answer, Answer):
        raise ValueError("answer must be an Answer.")

    if answer.status != "answered":
        raise ValueError(
            "answer.status must be 'answered'."
        )

    return answer


def _validate_context(context: AssembledContext) -> AssembledContext:
    """Require an AssembledContext."""

    if not isinstance(context, AssembledContext):
        raise ValueError("context must be an AssembledContext.")

    return context


def _validate_claims(
    claims: Sequence[str],
) -> tuple[str, ...]:
    """Require a non-empty sequence of trimmed claim strings."""

    if isinstance(claims, (str, bytes)) or not isinstance(
        claims,
        Sequence,
    ):
        raise ValueError("claims must be a non-empty sequence of strings.")

    if not claims:
        raise ValueError("claims must not be empty.")

    validated: list[str] = []

    for claim in claims:
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError(
                "claims must contain non-empty strings."
            )

        validated.append(claim.strip())

    return tuple(validated)


def _select_cited_passages(
    answer: Answer,
    context: AssembledContext,
) -> tuple[ContextPassage, ...]:
    """Resolve every Answer citation to canonical context passages."""

    answer_citations = answer.citations

    if not answer_citations:
        raise ValueError(
            "answer.citations must not be empty."
        )

    passage_by_source_id: dict[str, ContextPassage] = {
        passage.source_id: passage
        for passage in context.passages
    }

    cited_passages: list[ContextPassage] = []
    seen: set[str] = set()

    for citation in answer_citations:
        if not isinstance(citation, SourceCitation):
            raise ValueError(
                "answer.citations must contain SourceCitation objects."
            )

        source_id = citation.source_id

        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(
                "answer citation source_id cannot be empty."
            )

        normalized = source_id.strip()

        if normalized not in passage_by_source_id:
            raise ValueError(
                "Unknown or unauthorized source ID in "
                f"answer.citations: {normalized}"
            )

        if normalized in seen:
            raise ValueError(
                f"Duplicate citation ID in answer: {normalized}"
            )

        seen.add(normalized)
        cited_passages.append(passage_by_source_id[normalized])

    if not cited_passages:
        raise ValueError(
            "answer must contain at least one usable cited passage."
        )

    return tuple(cited_passages)


def _validate_candidate(
    candidate: ClaimVerificationCandidate,
) -> ClaimVerificationCandidate:
    """Reject malformed verifier output."""

    if not isinstance(candidate, ClaimVerificationCandidate):
        raise ValueError(
            "verifier must return a ClaimVerificationCandidate."
        )

    if not isinstance(candidate.status, str):
        raise ValueError(
            "ClaimVerificationCandidate.status must be a string."
        )

    if candidate.status not in _VERIFICATION_STATUSES:
        raise ValueError(
            "ClaimVerificationCandidate.status must be one of "
            "'supported', 'unsupported', or 'uncertain'."
        )

    if not isinstance(candidate.citation_ids, tuple):
        raise ValueError(
            "ClaimVerificationCandidate.citation_ids must be "
            "a tuple of strings."
        )

    return candidate


def _resolve_citations(
    citation_ids: Sequence[str],
    allowed_passages: tuple[ContextPassage, ...],
) -> tuple[SourceCitation, ...]:
    """Resolve allowed source IDs to canonical citations."""

    if isinstance(citation_ids, (str, bytes)) or not isinstance(
        citation_ids,
        Sequence,
    ):
        raise ValueError(
            "citation_ids must be a sequence of source ID strings."
        )

    citation_by_source_id: dict[str, SourceCitation] = {
        passage.source_id: passage.citation
        for passage in allowed_passages
    }

    resolved: list[SourceCitation] = []
    seen: set[str] = set()

    for source_id in citation_ids:
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("citation IDs cannot be empty strings.")

        normalized = source_id.strip()

        if normalized in seen:
            raise ValueError(
                f"Duplicate citation ID: {normalized}"
            )

        if normalized not in citation_by_source_id:
            raise ValueError(
                "Unknown or unauthorized source ID: "
                f"{normalized}"
            )

        seen.add(normalized)
        resolved.append(citation_by_source_id[normalized])

    return tuple(resolved)


def verify_claims(
    answer: Answer,
    claims: Sequence[str],
    context: AssembledContext,
    verifier: ClaimVerifier,
) -> VerifiedAnswer:
    """Verify claims in order without modifying the original Answer.

    The verifier is called once per claim with only passages cited by
    `answer`. It supplies a classification and source IDs. This function
    validates output, resolves canonical `SourceCitation`s from
    `context`, preserves order, rejects duplicate/unknown/unauthorized
    IDs, and does not determine semantic support itself.
    """

    answer = _validate_answer(answer)
    context = _validate_context(context)
    claims = _validate_claims(claims)

    if verifier is None:
        raise ValueError("verifier must not be None.")

    allowed_passages = _select_cited_passages(
        answer,
        context,
    )

    verifications: list[ClaimVerification] = []

    for claim in claims:
        candidate = verifier.verify(claim, allowed_passages)
        candidate = _validate_candidate(candidate)

        citations = _resolve_citations(
            candidate.citation_ids,
            allowed_passages,
        )

        verifications.append(
            ClaimVerification(
                claim=claim,
                status=candidate.status,
                citations=citations,
            )
        )

    return VerifiedAnswer(
        answer=answer,
        verifications=tuple(verifications),
    )
