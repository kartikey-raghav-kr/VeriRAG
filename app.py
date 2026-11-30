"""Streamlit UI for VeriRAG document ingestion and grounded question answering.

Reuses existing PDF/TXT extraction, chunking, CPU BGE embeddings, dense
retrieval, context assembly, Groq answer generation, and citation validation.
Documents and the combined index are kept only in the current session; no
database, or claim-level verification is used here.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from verirag.chunking.fixed_size import chunk_page
from verirag.embeddings.bge import (
    BGE_MAX_TOKENS,
    BGE_SPECIAL_TOKEN_RESERVE,
    BGEEmbedder,
    find_bge_tokenizer,
    validate_bge_text_token_limit,
)
from verirag.embeddings.tokenizer import BGETokenizer
from verirag.generation import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    Answer,
    AnswerGenerator,
    SourceCitation,
    assemble_context,
    generate_answer,
)
from verirag.generation.providers.groq import GroqAnswerGenerator
from verirag.pdf_extractor import extract_pdf
from verirag.retrieval.dense import DenseRetriever
from verirag.schemas import ChunkRecord, PageRecord
from verirag.txt_extractor import extract_txt


APP_TITLE = "VeriRAG — Evidence-grounded Document Assistant"
APP_SUBTITLE = "A calm, reproducible workspace for reviewing document evidence."
SUPPORTED_EXTENSIONS = {".pdf": "PDF", ".txt": "TXT"}
PREVIEW_CHAR_LIMIT = 600

# Existing backend chunking defaults for this app.
CHUNK_SIZE = 510
CHUNK_OVERLAP = 50
TOP_K = 5
EMBEDDING_BATCH_SIZE = 8

# BGE text models allow at most 512 total tokens, including
# special tokens. Chunks are produced at 510 source tokens, then re-checked
# with add_special_tokens=True; no text is silently truncated by this app.
EMBEDDING_MAX_TOKENS = BGE_MAX_TOKENS
SPECIAL_TOKEN_RESERVE = BGE_SPECIAL_TOKEN_RESERVE

DOCUMENTS_KEY = "processed_documents"
PROCESSED_KEYS_KEY = "processed_file_keys"
SUCCESS_STATUSES = {"success", "partial_success"}

# Session-state keys for the combined retrieval index and QA workflow.
INDEX_KEY = "combined_index"
INDEX_FINGERPRINT_KEY = "combined_index_fingerprint"
QUESTION_KEY = "verirag_question"
ANSWER_KEY = "verirag_answer"
LAST_QUESTION_KEY = "verirag_last_question"
ANSWER_ERROR_KEY = "verirag_answer_error"

# Progress callback: stage, completed work, total work, human-readable detail.
ProgressReporter = Callable[[str, int, int, str], None]


@dataclass(frozen=True)
class ProcessedDocument:
    """Metadata and extracted pages retained for this Streamlit session."""

    document_id: str
    filename: str
    file_type: str
    extraction_status: str
    page_count: int
    extracted_page_count: int
    pages: list[PageRecord]
    skipped_pages: list[int]
    warnings: list[str]
    fingerprint: str

    @property
    def preview(self) -> str:
        """Return a short plain-text preview from the extracted pages."""

        text = "\n\n".join(
            page.text.strip()
            for page in self.pages
            if page.text.strip()
        ).strip()

        if len(text) <= PREVIEW_CHAR_LIMIT:
            return text

        return text[:PREVIEW_CHAR_LIMIT].rstrip() + "\n…"


@dataclass(frozen=True)
class CombinedIndex:
    """One combined dense index over every processed document."""

    retriever: DenseRetriever
    chunks: tuple[ChunkRecord, ...]
    chunks_by_id: dict[str, ChunkRecord]
    fingerprint: str

    @property
    def has_chunks(self) -> bool:
        """Whether any usable chunks were created."""

        return bool(self.chunks)


def inject_styles() -> None:
    """Apply lightweight, dependency-free CSS styling."""

    st.markdown(
        """
        <style>
            :root {
                --verirag-navy: #0f172a;
                --verirag-blue: #2563eb;
                --verirag-slate: #64748b;
                --verirag-border: #e2e8f0;
                --verirag-surface: #ffffff;
                --verirag-background: #f8fafc;
            }

            .stApp {
                background-color: var(--verirag-background);
                color: var(--verirag-navy);
                isolation: isolate;
            }

            /* Faint, centered, non-interactive background watermark. */
            .block-container::before {
                content: "Raghuvanshi";
                position: fixed;
                left: 50%;
                top: 50%;
                right: auto;
                bottom: auto;
                z-index: -1;
                display: flex;
                align-items: center;
                justify-content: center;
                width: max-content;
                overflow: visible;
                color: rgba(15, 23, 42, 0.045);
                font-size: clamp(2.25rem, 6vw, 5rem);
                font-weight: 800;
                letter-spacing: 0.01em;
                line-height: 1;
                pointer-events: none;
                user-select: none;
                white-space: nowrap;
                transform: translate(-50%, -50%) rotate(-25deg);
                transform-origin: center;
            }

            .block-container {
                position: relative;
                z-index: 1;
                max-width: 1120px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }

            [data-testid="stSidebar"] {
                z-index: 2;
                background-color: #f1f5f9;
                border-right: 1px solid var(--verirag-border);
            }

            [data-testid="stSidebarContent"] {
                padding-top: 1.25rem;
            }

            h1, h2, h3 {
                color: var(--verirag-navy);
                letter-spacing: -0.02em;
            }

            [data-testid="stMetric"] {
                background: var(--verirag-surface);
                border: 1px solid var(--verirag-border);
                border-radius: 0.75rem;
                padding: 0.75rem;
            }

            .stButton > button {
                border-radius: 0.5rem;
                border: 1px solid var(--verirag-blue);
                font-weight: 600;
            }

            .stButton > button[kind="primary"] {
                background-color: var(--verirag-blue);
                color: white;
            }

            [data-testid="stFileUploader"] {
                border-radius: 0.75rem;
            }

            @media (max-width: 768px) {
                .block-container {
                    padding-top: 1rem;
                    padding-left: 1rem;
                    padding-right: 1rem;
                }

                .block-container::before {
                    font-size: clamp(1.5rem, 5vw, 2.75rem);
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize session-only document storage."""

    st.session_state.setdefault(DOCUMENTS_KEY, [])
    st.session_state.setdefault(PROCESSED_KEYS_KEY, set())
    st.session_state.setdefault(INDEX_KEY, None)
    st.session_state.setdefault(INDEX_FINGERPRINT_KEY, None)
    st.session_state.setdefault(QUESTION_KEY, "")
    st.session_state.setdefault(ANSWER_KEY, None)
    st.session_state.setdefault(LAST_QUESTION_KEY, "")
    st.session_state.setdefault(ANSWER_ERROR_KEY, None)


def fingerprint_upload(filename: str, raw_bytes: bytes) -> str:
    """Build a stable per-session identity for duplicate prevention."""

    digest = hashlib.sha256(raw_bytes).hexdigest()
    normalized_name = filename.strip().casefold()
    return f"{normalized_name}\0{len(raw_bytes)}\0{digest}"


def safe_temp_filename(filename: str, suffix: str) -> str:
    """Return a safe temporary filename while preserving the suffix."""

    stem = Path(filename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return f"{safe_stem or 'document'}{suffix}"


def extract_uploaded_document(
    *,
    uploaded_name: str,
    raw_bytes: bytes,
    document_id: str,
    fingerprint: str,
) -> ProcessedDocument:
    """Extract one uploaded file through VeriRAG's existing backend.

    Uploaded bytes are written to a temporary directory. The temporary path is
    passed to extract_pdf/extract_txt, and the directory is removed on exit.
    """

    original_name = Path(uploaded_name).name
    suffix = Path(original_name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type {suffix!r}. Supported: {supported}."
        )

    temp_filename = safe_temp_filename(original_name, suffix)

    with tempfile.TemporaryDirectory(prefix="verirag-upload-") as tmp_dir:
        temp_path = Path(tmp_dir) / temp_filename
        temp_path.write_bytes(raw_bytes)

        if suffix == ".pdf":
            report = extract_pdf(
                pdf_path=temp_path,
                document_id=document_id,
            )
            pages = list(report.extracted_pages)
            extraction_status = report.status
            page_count = report.total_pages
            skipped_pages = list(report.skipped_pages)
            warnings = list(report.warnings)
        else:
            page = extract_txt(
                txt_path=temp_path,
                document_id=document_id,
            )
            pages = [page]
            extraction_status = "success"
            page_count = 1
            skipped_pages = []
            warnings = []

    return ProcessedDocument(
        document_id=document_id,
        filename=original_name,
        file_type=SUPPORTED_EXTENSIONS[suffix],
        extraction_status=extraction_status,
        page_count=page_count,
        extracted_page_count=len(pages),
        pages=pages,
        skipped_pages=skipped_pages,
        warnings=warnings,
        fingerprint=fingerprint,
    )


def process_uploaded_documents(uploaded_files) -> None:
    """Process uploaded files once per session on explicit button click."""

    if not uploaded_files:
        st.warning("No documents selected. Choose PDF or TXT files first.")
        return

    documents: list[ProcessedDocument] = st.session_state[DOCUMENTS_KEY]
    processed_keys: set[str] = st.session_state[PROCESSED_KEYS_KEY]

    seen_this_click: set[str] = set()
    successful_count = 0
    duplicate_count = 0
    failed_count = 0
    total_files = len(uploaded_files)

    # Native Streamlit status + progress; progress is updated only after work.
    with st.status("Processing documents", expanded=True) as processing_status:
        progress_bar = st.progress(0.0, text="Preparing documents…")
        completed_files = 0

        def report(
            stage: str,
            completed: int,
            total: int,
            detail: str = "",
        ) -> None:
            total = max(total, 1)
            completed = max(0, min(completed, total))
            value = completed / total
            label = f"{stage} · {detail}".strip(" ·")
            progress_bar.progress(value, text=label)
            processing_status.update(label=label)

        try:
            for uploaded in uploaded_files:
                uploaded_name = Path(getattr(uploaded, "name", "") or "").name
                suffix = Path(uploaded_name).suffix.lower()
                processing_status.update(
                    label=(
                        f"File {completed_files + 1}/{total_files}: "
                        f"{uploaded_name or 'unknown'}"
                    )
                )

                if suffix not in SUPPORTED_EXTENSIONS:
                    failed_count += 1
                    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                    st.error(
                        f"Unsupported file type for {uploaded_name or 'unknown'}. "
                        f"Supported extensions: {supported}."
                    )
                    completed_files += 1
                    report(
                        "text extraction",
                        completed_files,
                        total_files,
                        uploaded_name,
                    )
                    continue

                try:
                    raw_bytes = uploaded.getvalue()
                    fingerprint = fingerprint_upload(uploaded_name, raw_bytes)
                except Exception as exc:  # noqa: BLE001 - per-file UI boundary
                    failed_count += 1
                    st.error(f"Could not read {uploaded_name}: {safe_error_message(exc)}")
                    completed_files += 1
                    report(
                        "text extraction",
                        completed_files,
                        total_files,
                        uploaded_name,
                    )
                    continue

                if fingerprint in processed_keys or fingerprint in seen_this_click:
                    duplicate_count += 1
                    st.info(
                        f"Skipped duplicate already processed in this session: "
                        f"{uploaded_name}"
                    )
                    completed_files += 1
                    report(
                        "text extraction",
                        completed_files,
                        total_files,
                        uploaded_name,
                    )
                    continue

                seen_this_click.add(fingerprint)
                document_id = f"doc_{uuid.uuid4().hex}"
                processing_status.update(
                    label=(
                        f"File {completed_files + 1}/{total_files}: "
                        f"text extraction · {uploaded_name}"
                    )
                )

                try:
                    document = extract_uploaded_document(
                        uploaded_name=uploaded_name,
                        raw_bytes=raw_bytes,
                        document_id=document_id,
                        fingerprint=fingerprint,
                    )
                except Exception as exc:  # noqa: BLE001 - keep UI alive
                    failed_count += 1
                    st.error(f"Could not process {uploaded_name}: {safe_error_message(exc)}")
                    completed_files += 1
                    report(
                        "text extraction",
                        completed_files,
                        total_files,
                        uploaded_name,
                    )
                    continue

                # extract_pdf has no callback; advance only after it returns.
                completed_files += 1
                report(
                    "text extraction",
                    completed_files,
                    total_files,
                    uploaded_name,
                )

                if document.extraction_status not in SUCCESS_STATUSES:
                    failed_count += 1
                    st.error(
                        f"Extraction failed for {uploaded_name}: "
                        f"status={document.extraction_status}."
                    )
                    for warning in document.warnings:
                        st.warning(warning)
                    if document.skipped_pages:
                        st.warning(
                            "Skipped PDF pages: "
                            + ", ".join(str(page) for page in document.skipped_pages)
                        )
                    continue

                documents.append(document)
                processed_keys.add(fingerprint)
                successful_count += 1

                if document.extraction_status == "partial_success":
                    st.warning(f"Partial extraction for {uploaded_name}.")

            # Build/refresh the combined index with real per-page and batch events.
            processing_status.update(label="Documents extracted; preparing combined index")
            get_or_build_combined_index(
                documents,
                session_state=st.session_state,
                progress=report,
            )

            if successful_count:
                st.success(f"Processed {successful_count} document(s).")
            if duplicate_count:
                st.info(f"Skipped {duplicate_count} duplicate file(s).")
            if failed_count:
                st.warning(f"{failed_count} file(s) could not be processed.")

            processing_status.update(
                label="Document processing complete",
                state="complete",
            )
        except Exception as exc:  # noqa: BLE001 - never leave progress stuck
            st.error(f"Document processing failed: {safe_error_message(exc)}")
            processing_status.update(
                label="Document processing failed",
                state="error",
            )
        finally:
            progress_bar.empty()


# --- Cached CPU models and combined retrieval index -----------------


@st.cache_resource
def get_tokenizer() -> BGETokenizer:
    """Load and reuse the BGE tokenizer; not called at module import."""

    return BGETokenizer()


@st.cache_resource
def get_embedder() -> BGEEmbedder:
    """Load and reuse the CPU BGE embedding model."""

    return BGEEmbedder(batch_size=EMBEDDING_BATCH_SIZE)


@st.cache_resource
def get_answer_generator() -> GroqAnswerGenerator:
    """Load and reuse the Groq provider without exposing credentials."""

    return GroqAnswerGenerator.from_env()


def combined_document_fingerprint(
    documents: list[ProcessedDocument] | tuple[ProcessedDocument, ...],
) -> str:
    """Return a stable fingerprint for the documents used in an index."""

    parts = sorted(
        f"{document.document_id}\0{document.fingerprint}"
        for document in documents
    )
    payload = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def document_fingerprints(
    documents: list[ProcessedDocument] | tuple[ProcessedDocument, ...],
) -> tuple[str, ...]:
    """Return sorted per-document fingerprints used to key the index."""

    return tuple(
        sorted(document.fingerprint for document in documents)
    )


def _report_progress(
    progress: ProgressReporter | None,
    stage: str,
    completed: int,
    total: int,
    detail: str = "",
) -> None:
    """Forward a real completed-work event to a progress callback."""

    if progress is not None:
        progress(stage, completed, total, detail)


def _validate_chunk_token_lengths(
    chunks: list[ChunkRecord],
    tokenizer,
) -> None:
    """Reject oversized chunks instead of silently truncating embeddings."""

    for chunk in chunks:
        validate_bge_text_token_limit(
            chunk.text,
            tokenizer,
            context=f"Chunk {chunk.chunk_id}",
        )


def _validate_query_token_length(question: str, embedder) -> None:
    """Reject BGE query overflow instead of silently truncating the query."""

    tokenizer = find_bge_tokenizer(embedder)

    if tokenizer is None:
        return

    instruction = getattr(embedder, "QUERY_INSTRUCTION", "")
    formatted_question = instruction + question.strip()
    validate_bge_text_token_limit(
        formatted_question,
        tokenizer,
        context="Question plus BGE query instruction",
    )


def build_combined_index(
    documents: list[ProcessedDocument] | tuple[ProcessedDocument, ...],
    *,
    tokenizer=None,
    embedder=None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    progress: ProgressReporter | None = None,
) -> CombinedIndex:
    """Chunk all processed documents and build one combined dense index."""

    documents = list(documents)
    fingerprint = combined_document_fingerprint(documents)

    usable_documents = [
        document
        for document in documents
        if document.pages
        and any(page.text.strip() for page in document.pages)
    ]

    if not usable_documents:
        _report_progress(progress, "index construction", 1, 1, "no usable chunks")
        return CombinedIndex(
            retriever=DenseRetriever(chunks=[], embeddings=[]),
            chunks=(),
            chunks_by_id={},
            fingerprint=fingerprint,
        )

    tokenizer = tokenizer if tokenizer is not None else get_tokenizer()
    chunks: list[ChunkRecord] = []
    total_pages = sum(
        1
        for document in usable_documents
        for page in document.pages
        if page.text.strip()
    )
    pages_done = 0

    _report_progress(
        progress,
        "chunking",
        0,
        total_pages,
        f"{total_pages} page(s)",
    )

    for document in usable_documents:
        for page in document.pages:
            if not page.text.strip():
                continue

            page_chunks = chunk_page(
                page=page,
                tokenizer=tokenizer,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            chunks.extend(page_chunks)
            pages_done += 1
            _report_progress(
                progress,
                "chunking",
                pages_done,
                total_pages,
                f"{page.filename} page {page.page_number}",
            )

    if not chunks:
        _report_progress(progress, "index construction", 1, 1, "no usable chunks")
        return CombinedIndex(
            retriever=DenseRetriever(chunks=[], embeddings=[]),
            chunks=(),
            chunks_by_id={},
            fingerprint=fingerprint,
        )

    # `chunk_page` splits pages rather than truncating a chunk. Re-check the
    # actual model tokenizer, including special tokens, before embedding.
    _validate_chunk_token_lengths(chunks, tokenizer)
    _report_progress(
        progress,
        "chunking",
        total_pages,
        total_pages,
        f"{len(chunks)} chunk(s)",
    )

    embedder = embedder if embedder is not None else get_embedder()
    embeddings = []
    total_chunks = len(chunks)
    _report_progress(
        progress,
        "embedding generation",
        0,
        total_chunks,
        f"{total_chunks} chunk(s)",
    )

    if progress is None:
        embeddings = list(embedder.encode(list(chunks)))
        _report_progress(
            progress,
            "embedding generation",
            total_chunks,
            total_chunks,
            f"{len(embeddings)} embedding(s)",
        )
    else:
        # Call the existing encoder per real CPU batch; advance after return.
        for start in range(0, total_chunks, EMBEDDING_BATCH_SIZE):
            batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
            embeddings.extend(embedder.encode(batch))
            _report_progress(
                progress,
                "embedding generation",
                len(embeddings),
                total_chunks,
                f"batch {start // EMBEDDING_BATCH_SIZE + 1}",
            )

    _report_progress(progress, "index construction", 0, 1, "DenseRetriever")
    retriever = DenseRetriever(
        chunks=list(chunks),
        embeddings=list(embeddings),
    )
    chunk_tuple = tuple(chunks)
    _report_progress(progress, "index construction", 1, 1, "combined index ready")

    return CombinedIndex(
        retriever=retriever,
        chunks=chunk_tuple,
        chunks_by_id={
            chunk.chunk_id: chunk for chunk in chunk_tuple
        },
        fingerprint=fingerprint,
    )


def get_or_build_combined_index(
    documents: list[ProcessedDocument] | tuple[ProcessedDocument, ...],
    *,
    session_state=None,
    tokenizer=None,
    embedder=None,
    progress: ProgressReporter | None = None,
) -> CombinedIndex:
    """Reuse session index; rebuild when document fingerprints change."""

    store = st.session_state if session_state is None else session_state
    documents = list(documents)
    fingerprint = combined_document_fingerprint(documents)
    cached = store.get(INDEX_KEY)

    if (
        isinstance(cached, CombinedIndex)
        and cached.fingerprint == fingerprint
        and store.get(INDEX_FINGERPRINT_KEY) == fingerprint
    ):
        return cached

    index = build_combined_index(
        documents,
        tokenizer=tokenizer,
        embedder=embedder,
        progress=progress,
    )
    store[ANSWER_KEY] = None
    store[INDEX_KEY] = index
    store[INDEX_FINGERPRINT_KEY] = fingerprint
    return index


def answer_question(
    question: str,
    index: CombinedIndex,
    *,
    embedder=None,
    answer_generator: AnswerGenerator | None = None,
    top_k: int = TOP_K,
    progress: ProgressReporter | None = None,
) -> Answer:
    """Retrieve top-k evidence and call generate_answer; no hidden abstention."""

    try:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        question = question.strip()
        embedder = embedder if embedder is not None else get_embedder()

        _report_progress(progress, "query embedding", 0, 1, "encoding question")
        _validate_query_token_length(question, embedder)
        query_vector = embedder.encode_query(question)
        _report_progress(progress, "query embedding", 1, 1, "query vector ready")

        _report_progress(progress, "retrieval", 0, 1, "searching combined index")
        results = index.retriever.search(query_vector, top_k=top_k)
        context = assemble_context(results, max_passages=top_k)
        _report_progress(
            progress,
            "retrieval",
            1,
            1,
            f"{len(context.passages)} passage(s)",
        )

        if not context.has_evidence or not context.passages:
            _report_progress(
                progress,
                "answer generation",
                0,
                1,
                "no evidence; deterministic abstention",
            )
            answer = generate_answer(question, context, answer_generator)
            _report_progress(progress, "answer generation", 1, 1, answer.status)
            _report_progress(progress, "completion", 1, 1, answer.status)
            return answer

        generator = (
            answer_generator
            if answer_generator is not None
            else get_answer_generator()
        )
        _report_progress(
            progress,
            "answer generation",
            0,
            1,
            "calling answer generator",
        )
        answer = generate_answer(question, context, generator)
        _report_progress(progress, "answer generation", 1, 1, answer.status)
        _report_progress(progress, "completion", 1, 1, answer.status)
        return answer
    except Exception as exc:
        _report_progress(
            progress,
            "failure",
            1,
            1,
            safe_error_message(exc),
        )
        raise


def resolve_citation_chunk(
    citation: SourceCitation,
    chunks_by_id: dict[str, ChunkRecord],
) -> ChunkRecord | None:
    """Resolve canonical citation metadata to the exact current ChunkRecord."""

    chunk = chunks_by_id.get(citation.chunk_id)

    if chunk is None:
        return None

    if (
        chunk.chunk_id != citation.chunk_id
        or chunk.document_id != citation.document_id
        or chunk.filename != citation.filename
        or chunk.page_number != citation.page_number
    ):
        return None

    return chunk


def citation_label(citation: SourceCitation) -> str:
    """Render distinguishable canonical citation metadata."""

    return (
        f"{citation.source_id} · {citation.filename} · "
        f"page {citation.page_number} · chunk {citation.chunk_id}"
    )


def safe_error_message(exc: Exception) -> str:
    """Concise error text with common secrets/headers redacted."""

    message = str(exc) or exc.__class__.__name__
    message = re.sub(
        r"(?i)(api[_-]?key|token|authorization|password)\s*[:=]\s*\S+",
        r"\1=<redacted>",
        message,
    )
    message = re.sub(
        r"(?i)\bbearer\s+\S+",
        "Bearer <redacted>",
        message,
    )
    message = re.sub(
        r"\b(?:sk|gsk)-[A-Za-z0-9_-]+",
        "<redacted>",
        message,
    )
    return message[:300]


def render_citation(
    citation: SourceCitation,
    chunks_by_id: dict[str, ChunkRecord],
) -> None:
    """Render expandable canonical citation and exact retrieved passage."""

    with st.expander(citation_label(citation)):
        st.caption(
            f"source_id={citation.source_id} · "
            f"document_id={citation.document_id} · "
            f"filename={citation.filename} · "
            f"page={citation.page_number} · chunk_id={citation.chunk_id}"
        )
        chunk = resolve_citation_chunk(citation, chunks_by_id)

        if chunk is None:
            st.warning(
                "Retrieved passage is unavailable in the current index."
            )
        else:
            st.text(chunk.text)
            st.caption("No original-PDF page link is available.")


def render_answer(
    answer: Answer,
    index: CombinedIndex,
) -> None:
    """Display answer status and every canonical citation."""

    st.markdown("#### Answer")
    st.write(answer.answer)
    st.caption(f"Answer status: {answer.status}")

    if answer.citations:
        st.markdown("#### Citations")
        for citation in answer.citations:
            render_citation(citation, index.chunks_by_id)
    else:
        st.caption("Citations: none")


def render_question_answering() -> None:
    """Render the Ask your documents section below uploads."""

    st.divider()
    st.subheader("Ask your documents")

    documents: list[ProcessedDocument] = st.session_state[DOCUMENTS_KEY]

    if not documents:
        st.info("Process at least one PDF or TXT document to ask questions.")
        return

    try:
        index = get_or_build_combined_index(
            documents,
            session_state=st.session_state,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(f"Could not build the document index: {safe_error_message(exc)}")
        return
    except Exception as exc:  # noqa: BLE001 - Streamlit boundary
        st.error(f"Could not build the document index: {safe_error_message(exc)}")
        return

    if not index.has_chunks:
        st.warning("No usable chunks were created from the processed documents.")
        return

    question = st.text_area(
        "Question",
        key=QUESTION_KEY,
        placeholder="Ask something about your uploaded documents…",
        height=100,
    )
    ask = st.button("Ask", type="primary", key="ask_question")

    if ask:
        st.session_state[ANSWER_KEY] = None
        with st.status("Answering question", expanded=True) as qa_status:
            qa_progress = st.progress(0.0, text="Preparing…")

            def report_qa(
                stage: str,
                completed: int,
                total: int,
                detail: str = "",
            ) -> None:
                total = max(total, 1)
                completed = max(0, min(completed, total))
                label = f"{stage} · {detail}".strip(" ·")
                qa_progress.progress(completed / total, text=label)
                qa_status.update(label=label)

            try:
                if not question.strip():
                    raise ValueError("Please enter a non-empty question.")

                answer = answer_question(
                    question,
                    index,
                    top_k=TOP_K,
                    progress=report_qa,
                )
                st.session_state[ANSWER_KEY] = answer
                st.session_state[LAST_QUESTION_KEY] = question.strip()
                st.session_state[ANSWER_ERROR_KEY] = None
                qa_status.update(
                    label="Question answered",
                    state="complete",
                )
            except (ValueError, RuntimeError, OSError) as exc:
                message = safe_error_message(exc)
                report_qa("failure", 1, 1, message)
                st.error(f"Could not answer question: {message}")
                st.session_state[ANSWER_ERROR_KEY] = message
                qa_status.update(
                    label="Question answering failed",
                    state="error",
                )
            except Exception as exc:  # noqa: BLE001 - API/UI boundary
                message = safe_error_message(exc)
                report_qa("failure", 1, 1, message)
                st.error(
                    "Could not answer question. "
                    f"Check GROQ_API_KEY and the Groq service. {message}"
                )
                st.session_state[ANSWER_ERROR_KEY] = message
                qa_status.update(
                    label="Question answering failed",
                    state="error",
                )
            finally:
                qa_progress.empty()

    answer = st.session_state.get(ANSWER_KEY)
    if isinstance(answer, Answer):
        render_answer(answer, index)


def render_sidebar_branding() -> None:
    """Render sidebar branding and restrained app context."""

    st.sidebar.markdown("## VeriRAG")
    st.sidebar.caption("Evidence-grounded documents")
    st.sidebar.divider()


def render_document_processing() -> None:
    """Render uploader and explicit Process Documents button."""

    st.subheader("Add documents")
    st.caption(
        "Upload PDF or TXT files. Nothing is processed until you click "
        "**Process Documents**."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Multiple files are supported. Duplicate files are skipped.",
    )

    if st.button("Process Documents", type="primary"):
        process_uploaded_documents(uploaded_files)


def render_sidebar_document_library() -> None:
    """Render compact sidebar document library."""

    documents: list[ProcessedDocument] = st.session_state[DOCUMENTS_KEY]

    st.sidebar.header("Document library")
    st.sidebar.caption(f"{len(documents)} document(s) processed")

    if not documents:
        st.sidebar.caption("No documents processed yet.")
        return

    for document in documents:
        st.sidebar.markdown(f"**{document.filename}**")
        st.sidebar.caption(
            f"{document.file_type} · {document.extraction_status} · "
            f"{document.page_count} page(s)"
        )


def render_document_card(document: ProcessedDocument) -> None:
    """Render one processed document as a clean card."""

    with st.container(border=True):
        name_col, type_col = st.columns([4, 1])

        with name_col:
            st.markdown(f"### {document.filename}")

        with type_col:
            st.markdown(f"`{document.file_type}`")

        st.caption(f"Document ID: `{document.document_id}`")

        status_col, pages_col, extracted_col = st.columns(3)
        status_col.metric("Extraction status", document.extraction_status)
        pages_col.metric("Page count", document.page_count)
        extracted_col.metric("Extracted pages", document.extracted_page_count)

        if document.skipped_pages:
            skipped = ", ".join(str(page) for page in document.skipped_pages)
            st.warning(f"Skipped PDF pages: {skipped}")

        if document.warnings:
            with st.expander("Extraction warnings"):
                for warning in document.warnings:
                    st.warning(warning)

        with st.expander("Extracted-text preview"):
            preview = document.preview
            st.text(preview or "No extracted text available.")


def render_document_library() -> None:
    """Render processed documents retained in session state."""

    documents: list[ProcessedDocument] = st.session_state[DOCUMENTS_KEY]

    st.divider()
    st.subheader("Processed documents")

    if not documents:
        st.caption(
            "Processed documents will appear here with status, page counts, "
            "warnings, and extracted-text previews."
        )
        return

    for document in documents:
        render_document_card(document)


def main() -> None:
    """Run the VeriRAG Streamlit interface."""

    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    init_session_state()

    render_sidebar_branding()

    st.title("VeriRAG")
    st.subheader("Evidence-grounded Document Assistant")
    st.caption(APP_SUBTITLE)

    render_document_processing()
    render_question_answering()
    render_sidebar_document_library()
    render_document_library()


if __name__ == "__main__":
    main()
