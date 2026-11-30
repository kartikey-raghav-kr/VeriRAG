"""Deterministic answer coordination with citation validation."""

from collections.abc import Sequence

from verirag.generation.schemas import (
    Answer,
    AnswerCandidate,
    AnswerGenerator,
    AssembledContext,
    SourceCitation,
)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence in the retrieved documents."
)


def _validate_question(question: str) -> str:
    """Require a non-empty question string."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    return question.strip()


def _validate_context(context: AssembledContext) -> AssembledContext:
    """Require an AssembledContext."""

    if not isinstance(context, AssembledContext):
        raise ValueError("context must be an AssembledContext.")

    return context


def _validate_candidate(
    candidate: AnswerCandidate,
) -> AnswerCandidate:
    """Reject malformed generator output."""

    if not isinstance(candidate, AnswerCandidate):
        raise ValueError(
            "generator must return an AnswerCandidate."
        )

    if (
        not isinstance(candidate.answer, str)
        or not candidate.answer.strip()
    ):
        raise ValueError(
            "AnswerCandidate.answer must be a non-empty string."
        )

    if not isinstance(candidate.citation_ids, tuple):
        raise ValueError(
            "AnswerCandidate.citation_ids must be a tuple of strings."
        )

    if candidate.status not in ("answered", "insufficient_evidence"):
        raise ValueError(
            "Candidate has an invalid answer status."
        )

    if (
        candidate.status == "answered"
        and len(candidate.citation_ids) == 0
    ):
        raise ValueError(
            "AnswerCandidate.citation_ids must not be empty when evidence exists."
        )

    if (
        candidate.status == "insufficient_evidence"
        and len(candidate.citation_ids) != 0
    ):
        raise ValueError(
            "Insufficient-evidence candidates cannot include citations."
        )

    return candidate


def _clean_citation_ids(
    citation_ids: Sequence[str],
) -> tuple[str, ...]:
    """Validate and normalize source IDs, rejecting duplicates."""

    if isinstance(citation_ids, (str, bytes)) or not isinstance(
        citation_ids,
        Sequence,
    ):
        raise ValueError(
            "citation_ids must be a sequence of source ID strings."
        )

    cleaned: list[str] = []
    seen: set[str] = set()

    for source_id in citation_ids:
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("citation IDs cannot be empty strings.")

        normalized = source_id.strip()

        if normalized in seen:
            raise ValueError(
                f"Duplicate citation ID: {normalized}"
            )

        seen.add(normalized)
        cleaned.append(normalized)

    return tuple(cleaned)


def _resolve_citations(
    citation_ids: Sequence[str],
    context: AssembledContext,
) -> tuple[SourceCitation, ...]:
    """Resolve source IDs to canonical citations from context."""

    cleaned_ids = _clean_citation_ids(citation_ids)

    citation_by_source_id: dict[str, SourceCitation] = {
        passage.citation.source_id: passage.citation
        for passage in context.passages
    }

    resolved: list[SourceCitation] = []

    for source_id in cleaned_ids:
        if source_id not in citation_by_source_id:
            raise ValueError(
                f"Unknown source ID: {source_id}"
            )

        resolved.append(citation_by_source_id[source_id])

    return tuple(resolved)


def generate_answer(
    question: str,
    context: AssembledContext,
    generator: AnswerGenerator,
) -> Answer:
    """Generate an answer or deterministically abstain.

    No generator is called when `context` has no evidence. The generator
    cannot supply citation metadata; only source IDs are accepted and
    they are resolved against `context.passages`.
    """

    question = _validate_question(question)
    context = _validate_context(context)

    if (
        not context.has_evidence
        or not context.passages
    ):
        return Answer(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            status="insufficient_evidence",
            citations=(),
        )

    if generator is None:
        raise ValueError("generator must not be None.")

    candidate = generator.generate(question, context)
    candidate = _validate_candidate(candidate)

    if candidate.status == "insufficient_evidence":
        return Answer(
            answer=candidate.answer.strip(),
            status="insufficient_evidence",
            citations=(),
        )

    citations = _resolve_citations(
        candidate.citation_ids,
        context,
    )

    return Answer(
        answer=candidate.answer.strip(),
        status="answered",
        citations=citations,
    )