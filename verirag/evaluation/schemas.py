"""Pydantic schemas for retrieval evaluation datasets and reports."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


QueryCategory = Literal[
    "direct",
    "conceptual",
    "multi_passage",
    "unanswerable",
]

EvaluationStatus = Literal[
    "evaluated",
    "skipped_unanswerable",
]


def _clean_metrics(value: dict[str, float]) -> dict[str, float]:
    """Validate metric names and values, returning stripped names."""

    cleaned: dict[str, float] = {}

    for name, score in value.items():
        stripped_name = name.strip()

        if not stripped_name:
            raise ValueError("Metric names cannot be empty.")

        if stripped_name in cleaned:
            raise ValueError(
                "Duplicate metric names are not allowed after trimming."
            )

        if not math.isfinite(score):
            raise ValueError("Metric values must be finite.")

        cleaned[stripped_name] = score

    return cleaned


class EvaluationQuery(BaseModel):
    """A single labelled retrieval question."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    category: QueryCategory
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    is_answerable: bool

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Question cannot be empty or whitespace only."
            )

        return value

    @field_validator("relevant_chunk_ids")
    @classmethod
    def validate_relevant_chunk_ids(
        cls,
        value: list[str],
    ) -> list[str]:
        cleaned: list[str] = []

        for chunk_id in value:
            stripped_id = chunk_id.strip()

            if not stripped_id:
                raise ValueError(
                    "Relevant chunk IDs cannot be empty."
                )

            cleaned.append(stripped_id)

        if len(cleaned) != len(set(cleaned)):
            raise ValueError(
                "Duplicate relevant chunk IDs are not allowed."
            )

        return cleaned

    @model_validator(mode="after")
    def validate_answerability(self):
        if self.category == "unanswerable":
            if self.is_answerable:
                raise ValueError(
                    "Unanswerable queries cannot be marked answerable."
                )

            if self.relevant_chunk_ids:
                raise ValueError(
                    "Unanswerable queries must have an empty "
                    "relevant_chunk_ids list."
                )
        else:
            if not self.is_answerable:
                raise ValueError(
                    "Non-unanswerable queries must be marked answerable."
                )

            if not self.relevant_chunk_ids:
                raise ValueError(
                    "Answerable queries must have at least one "
                    "relevant chunk ID."
                )

        return self


class ChunkingConfig(BaseModel):
    """Chunking settings used to produce an evaluation corpus."""

    model_config = ConfigDict(str_strip_whitespace=True)

    tokenizer: str = Field(min_length=1)
    chunk_size: int = Field(gt=0)
    overlap: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap >= self.chunk_size:
            raise ValueError(
                "Overlap must be smaller than chunk size."
            )

        return self


class DocumentManifest(BaseModel):
    """Provenance for one source document in the corpus."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    pages: int = Field(ge=1)
    chunks: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CorpusManifest(BaseModel):
    """Provenance for the frozen corpus used by an evaluation dataset."""

    total_chunks: int = Field(ge=1)
    chunking: ChunkingConfig
    documents: list[DocumentManifest] = Field(min_length=1)

    @field_validator("documents")
    @classmethod
    def validate_documents(
        cls,
        value: list[DocumentManifest],
    ) -> list[DocumentManifest]:
        document_ids = [
            document.document_id for document in value
        ]

        if len(document_ids) != len(set(document_ids)):
            raise ValueError(
                "Duplicate document IDs are not allowed."
            )

        return value

    @model_validator(mode="after")
    def validate_total_chunks(self):
        document_total = sum(
            document.chunks for document in self.documents
        )

        if document_total != self.total_chunks:
            raise ValueError(
                "total_chunks must equal the sum of document "
                "chunk counts."
            )

        return self


class EvaluationDataset(BaseModel):
    """A labelled retrieval benchmark and its corpus provenance."""

    model_config = ConfigDict(str_strip_whitespace=True)

    dataset_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    corpus_manifest: CorpusManifest
    queries: list[EvaluationQuery] = Field(min_length=1)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Description cannot be empty or whitespace only."
            )

        return value

    @field_validator("queries")
    @classmethod
    def validate_queries(
        cls,
        value: list[EvaluationQuery],
    ) -> list[EvaluationQuery]:
        query_ids = [query.query_id for query in value]

        if len(query_ids) != len(set(query_ids)):
            raise ValueError(
                "Duplicate query IDs are not allowed."
            )

        return value


class QueryEvaluationResult(BaseModel):
    """The ranked output and scores for one evaluated query."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query_id: str = Field(min_length=1)
    ranked_chunk_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    status: EvaluationStatus = "evaluated"

    @field_validator("ranked_chunk_ids")
    @classmethod
    def validate_ranked_chunk_ids(
        cls,
        value: list[str],
    ) -> list[str]:
        cleaned: list[str] = []

        for chunk_id in value:
            stripped_id = chunk_id.strip()

            if not stripped_id:
                raise ValueError(
                    "Ranked chunk IDs cannot be empty."
                )

            cleaned.append(stripped_id)

        if len(cleaned) != len(set(cleaned)):
            raise ValueError(
                "Duplicate ranked chunk IDs are not allowed."
            )

        return cleaned

    @field_validator("metrics")
    @classmethod
    def validate_metrics(
        cls,
        value: dict[str, float],
    ) -> dict[str, float]:
        return _clean_metrics(value)


class EvaluationReport(BaseModel):
    """Aggregate and per-query results for one evaluation run."""

    model_config = ConfigDict(str_strip_whitespace=True)

    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    k_values: list[int] = Field(min_length=1)
    evaluated_queries: int = Field(ge=0)
    skipped_queries: int = Field(ge=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    query_results: list[QueryEvaluationResult] = Field(
        default_factory=list
    )

    @field_validator("k_values")
    @classmethod
    def validate_k_values(cls, value: list[int]) -> list[int]:
        if any(k <= 0 for k in value):
            raise ValueError("k values must be positive.")

        if len(value) != len(set(value)):
            raise ValueError("k values must be unique.")

        return sorted(value)

    @field_validator("metrics")
    @classmethod
    def validate_metrics(
        cls,
        value: dict[str, float],
    ) -> dict[str, float]:
        return _clean_metrics(value)

    @model_validator(mode="after")
    def validate_report_counts(self):
        result_count = len(self.query_results)
        reported_count = (
            self.evaluated_queries + self.skipped_queries
        )

        if reported_count != result_count:
            raise ValueError(
                "evaluated_queries + skipped_queries must equal "
                "the number of query results."
            )

        result_ids = [
            result.query_id for result in self.query_results
        ]

        if len(result_ids) != len(set(result_ids)):
            raise ValueError(
                "Duplicate query IDs in query results are not allowed."
            )

        evaluated_count = sum(
            1
            for result in self.query_results
            if result.status == "evaluated"
        )
        skipped_count = result_count - evaluated_count

        if (
            evaluated_count != self.evaluated_queries
            or skipped_count != self.skipped_queries
        ):
            raise ValueError(
                "Query result statuses do not match the reported counts."
            )

        return self
