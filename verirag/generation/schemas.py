"""Immutable schemas for assembled retrieval context."""

from dataclasses import dataclass
from typing import Literal, Protocol

from verirag.schemas import ChunkRecord


@dataclass(frozen=True)
class SourceCitation:
    """Citation metadata for one retained source passage."""

    source_id: str
    chunk_id: str
    document_id: str
    filename: str
    page_number: int


@dataclass(frozen=True)
class ContextPassage:
    """A retained retrieval result in assembled context order."""

    source_id: str
    rank: int
    score: float
    chunk: ChunkRecord
    citation: SourceCitation

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def document_id(self) -> str:
        return self.chunk.document_id

    @property
    def filename(self) -> str:
        return self.chunk.filename

    @property
    def page_number(self) -> int:
        return self.chunk.page_number

    @property
    def text(self) -> str:
        return self.chunk.text


@dataclass(frozen=True)
class AssembledContext:
    """Rendered context and retained passages."""

    passages: tuple[ContextPassage, ...]
    rendered_text: str
    has_evidence: bool
    truncated: bool


AnswerStatus = Literal[
    "answered",
    "insufficient_evidence",
]


@dataclass(frozen=True)
class AnswerCandidate:
    """Untrusted candidate returned by an AnswerGenerator."""

    answer: str
    citation_ids: tuple[str, ...]
    status: AnswerStatus = "answered"


@dataclass(frozen=True)
class Answer:
    """Final answer with canonical citations from the context."""

    answer: str
    status: AnswerStatus
    citations: tuple[SourceCitation, ...]


class AnswerGenerator(Protocol):
    """Replaceable answer-generation backend."""

    def generate(
        self,
        question: str,
        context: AssembledContext,
    ) -> AnswerCandidate:
        """Return answer text and source IDs to cite."""
        ...


VerificationStatus = Literal[
    "supported",
    "unsupported",
    "uncertain",
]


@dataclass(frozen=True)
class ClaimVerificationCandidate:
    """Untrusted verifier output for one claim."""

    status: VerificationStatus
    citation_ids: tuple[str, ...]


@dataclass(frozen=True)
class ClaimVerification:
    """Validated verification result for one claim."""

    claim: str
    status: VerificationStatus
    citations: tuple[SourceCitation, ...]


@dataclass(frozen=True)
class VerifiedAnswer:
    """Original answer plus ordered per-claim verification results."""

    answer: Answer
    verifications: tuple[ClaimVerification, ...]


class ClaimVerifier(Protocol):
    """Replaceable claim-verification backend."""

    def verify(
        self,
        claim: str,
        passages: tuple[ContextPassage, ...],
    ) -> ClaimVerificationCandidate:
        """Classify a claim and return allowed source IDs."""
        ...
