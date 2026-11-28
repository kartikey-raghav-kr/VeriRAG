"""Interactive command-line interface for VeriRAG."""

from __future__ import annotations

import argparse
import uuid
from collections.abc import Sequence
from pathlib import Path

from verirag.chunking.fixed_size import chunk_page
from verirag.embeddings.bge import BGEEmbedder
from verirag.embeddings.tokenizer import BGETokenizer
from verirag.generation import assemble_context, generate_answer
from verirag.generation.schemas import Answer, SourceCitation
from verirag.generation.providers.groq import GroqAnswerGenerator
from verirag.pdf_extractor import extract_pdf
from verirag.retrieval.dense import DenseRetriever
from verirag.schemas import ChunkRecord, PageRecord
from verirag.txt_extractor import extract_txt

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
TOP_K = 5
BATCH_SIZE = 8
CHUNK_SIZE = 510
CHUNK_OVERLAP = 50


def generate_document_id() -> str:
    """Return a unique document ID for this processing session."""

    return f"doc_{uuid.uuid4().hex}"


def validate_document_path(path: Path) -> Path:
    """Validate file existence and supported extension."""

    path = path.expanduser()

    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension: {path.suffix!r}. "
            f"Supported extensions: {supported}"
        )

    return path


def extract_document_pages(
    path: Path,
    document_id: str,
) -> list[PageRecord]:
    """Extract a PDF or TXT document into normalized PageRecords."""

    path = validate_document_path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        report = extract_pdf(path, document_id=document_id)

        for warning in report.warnings:
            print(f"Extraction warning: {warning}")

        pages = list(report.extracted_pages)

        if not pages:
            raise ValueError(
                f"No extractable text found in PDF: {path}. "
                "The document may be image-only or empty; "
                "OCR is required."
            )

        return pages

    if suffix == ".txt":
        return [extract_txt(path, document_id=document_id)]

    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise ValueError(
        f"Unsupported file extension: {path.suffix!r}. "
        f"Supported extensions: {supported}"
    )


def build_chunks(
    pages: Sequence[PageRecord],
    tokenizer: BGETokenizer,
) -> list[ChunkRecord]:
    """Chunk all extracted pages using the existing BGE-compatible chunker."""

    chunks: list[ChunkRecord] = []

    for page in pages:
        chunks.extend(
            chunk_page(
                page=page,
                tokenizer=tokenizer,
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP,
            )
        )

    if not chunks:
        raise ValueError("No chunks could be created from the document.")

    return chunks


def build_retriever(
    chunks: Sequence[ChunkRecord],
    embedder: BGEEmbedder,
) -> DenseRetriever:
    """Generate corpus embeddings once and build an in-memory retriever."""

    embeddings = embedder.encode(list(chunks))

    return DenseRetriever(
        chunks=list(chunks),
        embeddings=embeddings,
    )


def format_citation(citation: SourceCitation) -> str:
    """Render canonical citation metadata without extra fields."""

    return (
        f"{citation.source_id}: {citation.filename}, "
        f"page {citation.page_number}, chunk {citation.chunk_id}"
    )


def print_answer(answer: Answer) -> None:
    """Display answer text, status, and citations."""

    print(f"\nAnswer: {answer.answer}")
    print(f"Status: {answer.status}")

    if answer.citations:
        print("Citations:")
        for citation in answer.citations:
            print(f"- {format_citation(citation)}")
    else:
        print("Citations: none")


def run_interactive_loop(
    *,
    retriever: DenseRetriever,
    embedder: BGEEmbedder,
    answer_generator: GroqAnswerGenerator,
    top_k: int = TOP_K,
) -> None:
    """Read questions until exit/quit or Ctrl+C."""

    try:
        while True:
            try:
                raw_question = input(
                    "\nQuestion (exit or quit to leave): "
                )
            except EOFError:
                print("\nEnd of input. Exiting.")
                break

            question = raw_question.strip()

            if not question:
                print("Empty question; please enter a question.")
                continue

            if question.lower() in {"exit", "quit"}:
                print("Exiting.")
                break

            try:
                query_vector = embedder.encode_query(question)
                results = retriever.search(
                    query_vector,
                    top_k=top_k,
                )

                context = assemble_context(
                    results,
                    max_passages=top_k,
                )

                answer = generate_answer(
                    question,
                    context,
                    answer_generator,
                )
                print_answer(answer)
            except (ValueError, RuntimeError, OSError) as exc:
                print(f"Error: {exc}")
    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")


def main(argv: Sequence[str] | None = None) -> int:
    """Run VeriRAG on one PDF/TXT document."""

    parser = argparse.ArgumentParser(
        prog="verirag",
        description=(
            "Ask questions about a PDF or TXT document "
            "using retrieved evidence."
        ),
    )
    parser.add_argument(
        "document",
        type=Path,
        help="Path to a PDF or TXT document.",
    )

    args = parser.parse_args(argv)

    try:
        document_path = validate_document_path(args.document)
        document_id = generate_document_id()

        pages = extract_document_pages(
            document_path,
            document_id=document_id,
        )

        tokenizer = BGETokenizer()
        embedder = BGEEmbedder(batch_size=BATCH_SIZE)

        chunks = build_chunks(pages, tokenizer)
        retriever = build_retriever(chunks, embedder)

        answer_generator = GroqAnswerGenerator.from_env()

        print(
            f"Loaded {document_path.name}: "
            f"{len(pages)} page(s), {len(chunks)} chunk(s). "
            f"Document ID: {document_id}"
        )

        run_interactive_loop(
            retriever=retriever,
            embedder=embedder,
            answer_generator=answer_generator,
            top_k=TOP_K,
        )

        return 0

    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")
        return 0

    except (
        FileNotFoundError,
        ValueError,
        UnicodeDecodeError,
        RuntimeError,
        OSError,
    ) as exc:
        print(f"Error: {exc}")
        return 1

    except Exception as exc:  # noqa: BLE001 - CLI boundary, no secrets printed
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
