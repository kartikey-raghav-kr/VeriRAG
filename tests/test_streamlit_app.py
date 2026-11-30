"""Focused tests for Streamlit document indexing and QA logic.

No real ML models are loaded and no live Groq API calls are made.
"""

import app
from verirag.generation import AnswerCandidate, SourceCitation
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord, EmbeddingRecord, PageRecord
from verirag.generation import INSUFFICIENT_EVIDENCE_MESSAGE


VECTOR = [1.0] + [0.0] * 383


def make_page(
    *,
    document_id: str,
    filename: str,
    page_number: int = 1,
    text: str,
) -> PageRecord:
    return PageRecord(
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        text=text,
    )


def make_document(
    *,
    document_id: str,
    filename: str,
    text: str,
    page_number: int = 1,
    fingerprint: str | None = None,
) -> app.ProcessedDocument:
    page = make_page(
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        text=text,
    )
    return app.ProcessedDocument(
        document_id=document_id,
        filename=filename,
        file_type="TXT",
        extraction_status="success",
        page_count=1,
        extracted_page_count=1,
        pages=[page],
        skipped_pages=[],
        warnings=[],
        fingerprint=fingerprint or f"fp-{document_id}",
    )


class FakeTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, token_ids: list[int]) -> str:
        # Tests use simple one-token-per-word chunks and short pages.
        return " ".join(f"token_{token_id}" for token_id in token_ids)


class WordTokenizer:
    def __init__(self) -> None:
        self.words: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.words = text.split()
        return list(range(len(self.words)))

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self.words[token_id] for token_id in token_ids)


class FakeEmbedder:
    def __init__(self) -> None:
        self.encode_calls: list[list[ChunkRecord]] = []
        self.query_calls: list[str] = []

    def encode(self, chunks: list[ChunkRecord]) -> list[EmbeddingRecord]:
        self.encode_calls.append(chunks)
        return [
            EmbeddingRecord(chunk_id=chunk.chunk_id, vector=VECTOR)
            for chunk in chunks
        ]

    def encode_query(self, question: str) -> list[float]:
        self.query_calls.append(question)
        return VECTOR


class FakeRetriever:
    def __init__(self, results=None) -> None:
        self.results = results or []
        self.search_calls: list[tuple[list[float], int]] = []

    def search(self, query_vector, top_k=5):
        self.search_calls.append((query_vector, top_k))
        return self.results


class FakeAnswerGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def generate(self, question, context):
        self.calls.append((question, context))
        return AnswerCandidate(
            answer="Grounded answer.",
            citation_ids=("S1",),
            status="answered",
        )


def make_result(chunk: ChunkRecord, score: float = 1.0) -> RetrievalResult:
    return RetrievalResult(chunk=chunk, score=score)


def make_index(results=None) -> app.CombinedIndex:
    retriever = FakeRetriever(results)
    return app.CombinedIndex(
        retriever=retriever,
        chunks=(),
        chunks_by_id={},
        fingerprint="test-index",
    )


def test_chunks_created_from_multiple_processed_documents():
    tokenizer = WordTokenizer()
    embedder = FakeEmbedder()
    doc1 = make_document(
        document_id="doc-a",
        filename="alpha.txt",
        text="Alpha document page one.",
    )
    doc2 = make_document(
        document_id="doc-b",
        filename="beta.txt",
        text="Beta document page one.",
        fingerprint="fp-doc-b",
    )

    index = app.build_combined_index(
        [doc1, doc2],
        tokenizer=tokenizer,
        embedder=embedder,
    )

    assert index.has_chunks
    assert {chunk.document_id for chunk in index.chunks} == {"doc-a", "doc-b"}
    assert {chunk.filename for chunk in index.chunks} == {"alpha.txt", "beta.txt"}
    assert {chunk.page_number for chunk in index.chunks} == {1}
    assert {chunk.chunk_id for chunk in index.chunks} == {
        "doc-a_p1_c1",
        "doc-b_p1_c1",
    }
    assert len(embedder.encode_calls) == 1
    assert len(embedder.encode_calls[0]) == len(index.chunks)


def test_document_metadata_survives_chunking_and_retrieval():
    tokenizer = WordTokenizer()
    embedder = FakeEmbedder()
    document = make_document(
        document_id="doc-meta",
        filename="report.pdf",
        page_number=7,
        text="Metadata must survive chunking.",
        fingerprint="fp-meta",
    )

    index = app.build_combined_index(
        [document],
        tokenizer=tokenizer,
        embedder=embedder,
    )
    results = index.retriever.search(VECTOR, top_k=5)

    assert results
    chunk = results[0].chunk
    assert chunk.document_id == "doc-meta"
    assert chunk.filename == "report.pdf"
    assert chunk.page_number == 7
    assert chunk.chunk_id == "doc-meta_p7_c1"
    assert chunk.text == "Metadata must survive chunking."
    assert index.chunks_by_id[chunk.chunk_id] == chunk


def test_combined_index_reused_and_rebuilt_when_fingerprints_change():
    tokenizer = WordTokenizer()
    embedder = FakeEmbedder()
    state: dict = {}
    doc1 = make_document(
        document_id="doc-a",
        filename="a.txt",
        text="A",
        fingerprint="fp-a",
    )
    doc2 = make_document(
        document_id="doc-b",
        filename="b.txt",
        text="B",
        fingerprint="fp-b",
    )

    first = app.get_or_build_combined_index(
        [doc1],
        session_state=state,
        tokenizer=tokenizer,
        embedder=embedder,
    )
    second = app.get_or_build_combined_index(
        [doc1],
        session_state=state,
        tokenizer=tokenizer,
        embedder=embedder,
    )

    assert first is second
    assert len(embedder.encode_calls) == 1
    assert state[app.INDEX_FINGERPRINT_KEY] == first.fingerprint

    third = app.get_or_build_combined_index(
        [doc1, doc2],
        session_state=state,
        tokenizer=tokenizer,
        embedder=embedder,
    )

    assert third is not first
    assert third.fingerprint != first.fingerprint
    assert len(embedder.encode_calls) == 2
    assert {chunk.document_id for chunk in third.chunks} == {"doc-a", "doc-b"}

    changed_doc1 = make_document(
        document_id="doc-a",
        filename="a.txt",
        text="A changed",
        fingerprint="fp-a-changed",
    )
    fourth = app.get_or_build_combined_index(
        [changed_doc1],
        session_state=state,
        tokenizer=tokenizer,
        embedder=embedder,
    )

    assert fourth.fingerprint != third.fingerprint
    assert len(embedder.encode_calls) == 3


def test_repeated_questions_reuse_cached_model_resources(monkeypatch):
    app.get_tokenizer.clear()
    app.get_embedder.clear()
    app.get_answer_generator.clear()

    tokenizers_created = []
    embedders_created = []
    generators_created = []
    fake_tokenizer = WordTokenizer()
    fake_embedder = FakeEmbedder()
    fake_generator = FakeAnswerGenerator()

    monkeypatch.setattr(
        app,
        "BGETokenizer",
        lambda: tokenizers_created.append(fake_tokenizer) or fake_tokenizer,
    )
    monkeypatch.setattr(
        app,
        "BGEEmbedder",
        lambda batch_size: embedders_created.append(batch_size) or fake_embedder,
    )
    monkeypatch.setattr(
        app.GroqAnswerGenerator,
        "from_env",
        classmethod(lambda cls: generators_created.append(1) or fake_generator),
    )

    app.get_tokenizer()
    app.get_tokenizer()
    assert len(tokenizers_created) == 1

    # Repeated questions use cached embedder and answer-generator resources.
    chunk = ChunkRecord(
        document_id="doc-a",
        filename="a.txt",
        page_number=1,
        chunk_id="doc-a_p1_c1",
        text="A",
    )
    index = app.CombinedIndex(
        retriever=FakeRetriever([make_result(chunk)]),
        chunks=(chunk,),
        chunks_by_id={chunk.chunk_id: chunk},
        fingerprint="fp",
    )

    app.answer_question("first question", index)
    app.answer_question("second question", index)

    assert embedders_created == [app.EMBEDDING_BATCH_SIZE]
    assert len(generators_created) == 1
    assert len(fake_embedder.query_calls) == 2
    assert len(fake_generator.calls) == 2


def test_question_retrieves_evidence_and_calls_answer_generation():
    chunk = ChunkRecord(
        document_id="doc-a",
        filename="a.txt",
        page_number=1,
        chunk_id="doc-a_p1_c1",
        text="The answer is in this passage.",
    )
    retriever = FakeRetriever([make_result(chunk, score=0.9)])
    embedder = FakeEmbedder()
    generator = FakeAnswerGenerator()
    index = app.CombinedIndex(
        retriever=retriever,
        chunks=(chunk,),
        chunks_by_id={chunk.chunk_id: chunk},
        fingerprint="fp",
    )

    answer = app.answer_question(
        "What is the answer?",
        index,
        embedder=embedder,
        answer_generator=generator,
        top_k=5,
    )

    assert embedder.query_calls == ["What is the answer?"]
    assert retriever.search_calls == [(VECTOR, 5)]
    assert len(generator.calls) == 1
    assert generator.calls[0][0] == "What is the answer?"
    assert answer.status == "answered"
    assert answer.answer == "Grounded answer."
    assert answer.citations[0].chunk_id == chunk.chunk_id
    assert answer.citations[0].filename == chunk.filename
    assert answer.citations[0].page_number == chunk.page_number


def test_empty_no_evidence_context_does_not_call_groq():
    embedder = FakeEmbedder()
    generator = FakeAnswerGenerator()
    index = make_index(results=[])

    answer = app.answer_question(
        "What is not present?",
        index,
        embedder=embedder,
        answer_generator=generator,
    )

    assert answer.status == "insufficient_evidence"
    assert answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert answer.citations == ()
    assert generator.calls == []


def test_empty_questions_rejected_before_retrieval_or_groq():
    embedder = FakeEmbedder()
    generator = FakeAnswerGenerator()
    retriever = FakeRetriever([])
    index = app.CombinedIndex(
        retriever=retriever,
        chunks=(),
        chunks_by_id={},
        fingerprint="fp",
    )

    for question in ["", "   ", "\n\t"]:
        try:
            app.answer_question(
                question,
                index,
                embedder=embedder,
                answer_generator=generator,
            )
        except ValueError as exc:
            assert "non-empty" in str(exc)
        else:
            raise AssertionError("Expected ValueError")

    assert embedder.query_calls == []
    assert retriever.search_calls == []
    assert generator.calls == []


def test_citation_display_resolves_correct_filename_page_and_passage():
    chunk = ChunkRecord(
        document_id="doc-meta",
        filename="report.pdf",
        page_number=7,
        chunk_id="doc-meta_p7_c1",
        text="Exact retrieved passage text.",
    )
    citation = SourceCitation(
        source_id="S1",
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page_number=chunk.page_number,
    )

    resolved = app.resolve_citation_chunk(
        citation,
        {chunk.chunk_id: chunk},
    )

    assert resolved == chunk
    assert resolved.filename == "report.pdf"
    assert resolved.page_number == 7
    assert resolved.text == "Exact retrieved passage text."
    label = app.citation_label(citation)
    assert "report.pdf" in label
    assert "page 7" in label
    assert chunk.chunk_id in label
    assert citation.document_id != resolved.document_id or resolved.document_id == "doc-meta"

    wrong_page = SourceCitation(
        source_id="S1",
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        page_number=8,
    )
    assert app.resolve_citation_chunk(wrong_page, {chunk.chunk_id: chunk}) is None


def test_invalid_question_type_rejected():
    index = make_index()
    try:
        app.answer_question(None, index)  # type: ignore[arg-type]
    except ValueError as exc:
        assert "non-empty string" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_build_combined_index_reports_actual_page_and_batch_progress():
    events = []
    tokenizer = WordTokenizer()
    embedder = FakeEmbedder()
    doc1 = make_document(
        document_id="doc-a",
        filename="a.txt",
        text="A",
        fingerprint="fp-a",
    )
    doc2 = make_document(
        document_id="doc-b",
        filename="b.txt",
        text="B",
        fingerprint="fp-b",
    )

    app.build_combined_index(
        [doc1, doc2],
        tokenizer=tokenizer,
        embedder=embedder,
        progress=lambda stage, completed, total, detail: events.append(
            (stage, completed, total, detail)
        ),
    )

    stages = [event[0] for event in events]
    assert "chunking" in stages
    assert "embedding generation" in stages
    assert "index construction" in stages

    # Per-page chunking events reflect real completed pages.
    page_events = [event for event in events if event[0] == "chunking"]
    assert (1, 2) in [(event[1], event[2]) for event in page_events]
    assert (2, 2) in [(event[1], event[2]) for event in page_events]

    # Per-batch embedding events reflect actual encoder returns.
    embedding_events = [
        event for event in events if event[0] == "embedding generation"
    ]
    assert (0, 2) in [(event[1], event[2]) for event in embedding_events]
    assert (2, 2) in [(event[1], event[2]) for event in embedding_events]
    assert len(embedder.encode_calls) == 1


def test_answer_question_reports_query_retrieval_generation_and_completion():
    events = []
    chunk = ChunkRecord(
        document_id="doc-a",
        filename="a.txt",
        page_number=1,
        chunk_id="doc-a_p1_c1",
        text="Evidence.",
    )
    index = app.CombinedIndex(
        retriever=FakeRetriever([make_result(chunk)]),
        chunks=(chunk,),
        chunks_by_id={chunk.chunk_id: chunk},
        fingerprint="fp",
    )

    app.answer_question(
        "What?",
        index,
        embedder=FakeEmbedder(),
        answer_generator=FakeAnswerGenerator(),
        progress=lambda stage, completed, total, detail: events.append(
            (stage, completed, total, detail)
        ),
    )

    stages = [event[0] for event in events]
    assert stages[0] == "query embedding"
    assert "query embedding" in stages
    assert "retrieval" in stages
    assert "answer generation" in stages
    assert "completion" in stages
    assert "failure" not in stages


def test_answer_question_reports_failure_and_reraises():
    events = []
    index = make_index(results=[])

    class BrokenEmbedder:
        def encode_query(self, question):
            raise RuntimeError("embedding failed")

    try:
        app.answer_question(
            "What?",
            index,
            embedder=BrokenEmbedder(),
            progress=lambda stage, completed, total, detail: events.append(
                (stage, completed, total, detail)
            ),
        )
    except RuntimeError as exc:
        assert "embedding failed" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError")

    assert any(event[0] == "failure" for event in events)


def test_oversized_query_rejected_without_truncation_or_embedding():
    embedder = FakeEmbedder()
    embedder.model = type(  # type: ignore[attr-defined]
        "FakeModel",
        (),
        {"tokenizer": WordTokenizer()},
    )()
    question = " ".join(["word"] * 600)
    events = []

    try:
        app.answer_question(
            question,
            make_index(),
            embedder=embedder,
            progress=lambda stage, completed, total, detail: events.append(
                (stage, completed, total, detail)
            ),
        )
    except ValueError as exc:
        message = str(exc)
        assert "Refusing silent truncation" in message
    else:
        raise AssertionError("Expected ValueError")

    assert embedder.query_calls == []
    assert any(event[0] == "failure" for event in events)


def test_oversized_chunk_rejected_without_text_truncation():
    tokenizer = WordTokenizer()
    chunk = ChunkRecord(
        document_id="doc-a",
        filename="a.txt",
        page_number=1,
        chunk_id="doc-a_p1_c1",
        text=" ".join(["word"] * 600),
    )
    original_text = chunk.text

    try:
        app._validate_chunk_token_lengths([chunk], tokenizer)
    except ValueError as exc:
        assert "silent truncation" in str(exc)
    else:
        raise AssertionError("Expected ValueError")

    assert chunk.text == original_text
