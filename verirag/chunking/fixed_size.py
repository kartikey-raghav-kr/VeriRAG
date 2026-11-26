from typing import Protocol

from verirag.schemas import ChunkRecord, PageRecord


class Tokenizer(Protocol):
    """Interface required by the fixed-size chunker."""

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs."""
        ...

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back into text."""
        ...


def chunk_page(
    page: PageRecord,
    tokenizer: Tokenizer,
    chunk_size: int = 512,
    overlap: int = 50,
) -> list[ChunkRecord]:
    """Split one page into fixed-size, overlapping token chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    token_ids = tokenizer.encode(page.text)

    if not token_ids:
        return []

    chunks = []
    step_size = chunk_size - overlap

    for start in range(0, len(token_ids), step_size):
        end = start + chunk_size
        chunk_tokens = token_ids[start:end]

        chunk_text = tokenizer.decode(chunk_tokens).strip()

        if not chunk_text:
            raise ValueError(
                "Tokenizer produced an empty chunk from non-empty token IDs."
            )

        chunk_number = len(chunks) + 1

        chunk = ChunkRecord(
            document_id=page.document_id,
            filename=page.filename,
            page_number=page.page_number,
            chunk_id=(
                f"{page.document_id}_p{page.page_number}_c{chunk_number}"
            ),
            text=chunk_text,
        )

        chunks.append(chunk)

        if end >= len(token_ids):
            break

    return chunks

