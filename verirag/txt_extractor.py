"""Extract a TXT file as a single-page PageRecord."""

from pathlib import Path

from verirag.schemas import PageRecord


def extract_txt(txt_path: str | Path, document_id: str) -> PageRecord:
    """Read a UTF-8 TXT file as one logical page.

    A UTF-8 BOM is accepted and removed. Invalid UTF-8 is not silently
    replaced. Empty or whitespace-only files are rejected.
    """

    txt_path = Path(txt_path)

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    if not txt_path.is_file():
        raise FileNotFoundError(f"TXT file not found: {txt_path}")

    try:
        text = txt_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Invalid UTF-8 in TXT file {txt_path}: {exc}"
        ) from exc

    if not text.strip():
        raise ValueError(
            f"TXT file is empty or whitespace-only: {txt_path}"
        )

    return PageRecord(
        document_id=document_id,
        filename=txt_path.name,
        page_number=1,
        text=text,
    )
