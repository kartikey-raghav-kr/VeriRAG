import pymupdf
import pymupdf4llm

from pathlib import Path

from verirag.schemas import PageRecord, ExtractionReport


def _extract_page_text(document, page_index: int) -> str:
    """Extract Markdown text from one PDF page."""

    page_chunks = pymupdf4llm.to_markdown(
        document,
        pages=[page_index],
        page_chunks=True,
        use_ocr=False,
    )

    if not page_chunks:
        return ""

    return page_chunks[0]["text"].strip()


def extract_pdf(pdf_path: str | Path, document_id: str) -> ExtractionReport:
    """Extract a PDF page by page and return an extraction report."""

    pdf_path = Path(pdf_path)

    if not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    filename = pdf_path.name

    extracted_pages = []
    skipped_pages = []
    warnings = []

    with pymupdf.open(pdf_path) as document:
        total_pages = len(document)

        if total_pages == 0:
            raise ValueError("PDF contains no pages.")

        for page_index in range(total_pages):
            page_number = page_index + 1

            text = _extract_page_text(document, page_index)

            if not text:
                skipped_pages.append(page_number)
                warnings.append(
                    f"Page {page_number}: No extractable text found; OCR may be required."
                )
                continue

            page_record = PageRecord(
                document_id=document_id,
                filename=filename,
                page_number=page_number,
                text=text,
            )

            extracted_pages.append(page_record)

    if not skipped_pages:
        status = "success"
    elif extracted_pages:
        status = "partial_success"
    else:
        status = "failure"

    return ExtractionReport(
        document_id=document_id,
        filename=filename,
        total_pages=total_pages,
        extracted_pages=extracted_pages,
        skipped_pages=skipped_pages,
        warnings=warnings,
        status=status,
    )
