"""Load and validate retrieval evaluation datasets and corpora."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from verirag.evaluation.schemas import EvaluationDataset
from verirag.schemas import ChunkRecord


@dataclass(frozen=True)
class LoadedEvaluationDataset:
    """A validated evaluation dataset paired with its loaded corpus.

    Attributes:
        dataset: The validated benchmark definition.
        chunks: Corpus chunks in the order they appear in the JSONL file.
    """

    dataset: EvaluationDataset
    chunks: list[ChunkRecord]


def _read_text(path: Path, label: str) -> str:
    """Read a UTF-8 text file, raising clear errors for missing paths."""

    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")

    if not path.is_file():
        raise ValueError(f"{label} path is not a file: {path}")

    return path.read_text(encoding="utf-8")


def _load_dataset(path: Path) -> EvaluationDataset:
    """Parse and validate the evaluation dataset JSON file."""

    text = _read_text(path, "Evaluation dataset")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in evaluation dataset {path}: {exc}"
        ) from exc

    try:
        return EvaluationDataset.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(
            f"Invalid evaluation dataset in {path}: {exc}"
        ) from exc


def _load_corpus(path: Path) -> list[ChunkRecord]:
    """Parse and validate the corpus JSONL file."""

    text = _read_text(path, "Corpus")

    chunks: list[ChunkRecord] = []
    chunks_by_id: dict[str, ChunkRecord] = {}

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in corpus {path} on line "
                f"{line_number}: {exc}"
            ) from exc

        try:
            chunk = ChunkRecord.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid chunk record in corpus {path} on line "
                f"{line_number}: {exc}"
            ) from exc

        if chunk.chunk_id in chunks_by_id:
            raise ValueError(
                f"Duplicate chunk ID in corpus {path}: "
                f"{chunk.chunk_id}"
            )

        chunks_by_id[chunk.chunk_id] = chunk
        chunks.append(chunk)

    if not chunks:
        raise ValueError(f"Corpus file is empty: {path}")

    return chunks


def _validate_corpus_against_manifest(
    dataset: EvaluationDataset,
    chunks: list[ChunkRecord],
    corpus_path: Path,
) -> None:
    """Check corpus size, document IDs, and per-document counts."""

    manifest = dataset.corpus_manifest

    if len(chunks) != manifest.total_chunks:
        raise ValueError(
            f"Corpus manifest total_chunks={manifest.total_chunks} "
            f"does not match loaded corpus size={len(chunks)} "
            f"in {corpus_path}."
        )

    manifest_document_ids = {
        document.document_id for document in manifest.documents
    }
    actual_document_ids = {
        chunk.document_id for chunk in chunks
    }

    if actual_document_ids != manifest_document_ids:
        missing = sorted(
            manifest_document_ids - actual_document_ids
        )
        unexpected = sorted(
            actual_document_ids - manifest_document_ids
        )

        raise ValueError(
            "Corpus document IDs do not match the manifest. "
            f"Missing: {missing}; unexpected: {unexpected}."
        )

    actual_counts = Counter(
        chunk.document_id for chunk in chunks
    )
    mismatches = []

    for document in manifest.documents:
        actual_count = actual_counts[document.document_id]

        if actual_count != document.chunks:
            mismatches.append(
                f"{document.document_id}: manifest="
                f"{document.chunks}, actual={actual_count}"
            )

    if mismatches:
        raise ValueError(
            "Per-document chunk counts do not match the manifest: "
            + "; ".join(mismatches)
        )


def load_evaluation_dataset(
    dataset_path: str | Path,
    corpus_path: str | Path,
) -> LoadedEvaluationDataset:
    """Load and validate an evaluation dataset and its frozen corpus.

    Args:
        dataset_path: Path to the benchmark JSON file.
        corpus_path: Path to the corpus JSONL file.

    Returns:
        A LoadedEvaluationDataset containing the validated dataset and
        the corpus chunks in file order.

    Raises:
        FileNotFoundError: If either path does not exist.
        ValueError: If a file is not a file, JSON is malformed, a
            record is invalid, chunk IDs are duplicated, a gold chunk
            ID is missing, or the corpus does not match the manifest.
    """

    dataset_path = Path(dataset_path)
    corpus_path = Path(corpus_path)

    dataset = _load_dataset(dataset_path)
    chunks = _load_corpus(corpus_path)

    chunks_by_id = {
        chunk.chunk_id: chunk for chunk in chunks
    }

    for query in dataset.queries:
        for chunk_id in query.relevant_chunk_ids:
            if chunk_id not in chunks_by_id:
                raise ValueError(
                    f"Query '{query.query_id}' references unknown "
                    f"chunk ID: {chunk_id}"
                )

    _validate_corpus_against_manifest(
        dataset,
        chunks,
        corpus_path,
    )

    return LoadedEvaluationDataset(
        dataset=dataset,
        chunks=chunks,
    )
