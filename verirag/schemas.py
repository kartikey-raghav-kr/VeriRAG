import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PageRecord(BaseModel):
    """Represents one successfully extracted PDF page."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Extracted page text cannot be empty or whitespace only."
            )
        return value


class ChunkRecord(BaseModel):
    """Represents one text chunk extracted from a PDF page."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Chunk text cannot be empty or whitespace only."
            )
        return value


class EmbeddingRecord(BaseModel):
    """Stores an embedding vector linked to its original text chunk."""

    chunk_id: str = Field(min_length=1)
    vector: list[float] = Field(min_length=384, max_length=384)

    @field_validator("vector")
    @classmethod
    def validate_vector(cls, value: list[float]) -> list[float]:
        if not all(math.isfinite(number) for number in value):
            raise ValueError(
                "Embedding vector must contain only finite numbers."
            )

        return value


class ExtractionReport(BaseModel):
    """Summarizes the outcome of extracting a PDF document."""

    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)

    total_pages: int = Field(ge=1)

    extracted_pages: list[PageRecord] = Field(default_factory=list)
    skipped_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    status: Literal["success", "partial_success", "failure"]

    @model_validator(mode="after")
    def validate_extraction_result(self):
        extracted_numbers = [
            page.page_number for page in self.extracted_pages
        ]
        skipped_numbers = self.skipped_pages

        # Check duplicate page numbers
        if len(extracted_numbers) != len(set(extracted_numbers)):
            raise ValueError("Duplicate extracted page numbers are not allowed.")

        if len(skipped_numbers) != len(set(skipped_numbers)):
            raise ValueError("Duplicate skipped page numbers are not allowed.")

        # Check page-number boundaries
        all_numbers = extracted_numbers + skipped_numbers

        if any(number < 1 or number > self.total_pages for number in all_numbers):
            raise ValueError("Page numbers must be within the document boundaries.")

        # Check that extracted pages belong to this report
        for page in self.extracted_pages:
            if page.document_id != self.document_id:
                raise ValueError("Extracted page has a mismatched document ID.")

            if page.filename != self.filename:
                raise ValueError("Extracted page has a mismatched filename.")

        # A page cannot be both extracted and skipped
        if set(extracted_numbers) & set(skipped_numbers):
            raise ValueError("A page cannot be both extracted and skipped.")

        # Every page must be accounted for
        accounted_pages = set(all_numbers)
        expected_pages = set(range(1, self.total_pages + 1))

        if accounted_pages != expected_pages:
            raise ValueError("Every document page must be extracted or skipped.")

        # Validate report status
        if self.status == "success":
            if skipped_numbers:
                raise ValueError("Successful extraction cannot contain skipped pages.")

        elif self.status == "partial_success":
            if not extracted_numbers or not skipped_numbers:
                raise ValueError(
                    "Partial success requires both extracted and skipped pages."
                )

        elif self.status == "failure":
            if extracted_numbers:
                raise ValueError("Failed extraction cannot contain extracted pages.")

        return self	
