from dataclasses import dataclass

from verirag.schemas import ChunkRecord


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk and its retrieval score."""

    chunk: ChunkRecord
    score: float
