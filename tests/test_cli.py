from pathlib import Path

import pytest

import verirag.cli as cli
from verirag.generation.schemas import Answer, SourceCitation
from verirag.schemas import (
    ChunkRecord,
    EmbeddingRecord,
    ExtractionReport,
    PageRecord,
)


def make_page(
    document_id="doc1",
    filename="sample.pdf",
    page_number=1,
    text="Page text.",
):
    return PageRecord(
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        text=text,
    )


def make_chunk(
    chunk_id="c1",
    document_id="doc1",
    filename="sample.pdf",
    page_number=1,
    text="Chunk text.",
):
    return ChunkRecord(
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        chunk_id=chunk_id,
        text=text,
    )


def make_report(
    *,
    document_id="doc1",
    filename="sample.pdf",
    extracted_pages=None,
    skipped_pages=None,
    warnings=None,
    status="success",
    total_pages=1,
):
    return ExtractionReport(
        document_id=document_id,
        filename=filename,
        total_pages=total_pages,
        extracted_pages=extracted_pages or [],
        skipped_pages=skipped_pages or [],
        warnings=warnings or [],
        status=status,
    )


class FakeRetriever:
    def __init__(self, results=None):
        self.results = results or []
        self.search_calls = []

    def search(self, query_vector, top_k=5):
        self.search_calls.append(
            {"query_vector": query_vector, "top_k": top_k}
        )
        return self.results


class FakeEmbedder:
    def __init__(self, batch_size=8):
        self.batch_size = batch_size
        self.encode_calls = []
        self.query_calls = []

    def encode(self, chunks):
        self.encode_calls.append(chunks)
        return [
            EmbeddingRecord(
                chunk_id=chunk.chunk_id,
                vector=[1.0] + [0.0] * 383,
            )
            for chunk in chunks
        ]

    def encode_query(self, question):
        self.query_calls.append(question)
        return [1.0] + [0.0] * 383


# --- generate_document_id -------------------------------------------


def test_generate_document_id_is_non_empty_and_unique():
    first = cli.generate_document_id()
    second = cli.generate_document_id()

    assert first
    assert second
    assert isinstance(first, str)
    assert first != second


# --- validate_document_path -----------------------------------------


def test_validate_document_path_accepts_pdf_and_txt(tmp_path):
    pdf = tmp_path / "a.pdf"
    txt = tmp_path / "b.txt"
    upper_pdf = tmp_path / "c.PDF"
    upper_txt = tmp_path / "d.TXT"

    for path in (pdf, txt, upper_pdf, upper_txt):
        path.write_text("x", encoding="utf-8")

    assert cli.validate_document_path(pdf) == pdf
    assert cli.validate_document_path(txt) == txt
    assert cli.validate_document_path(upper_pdf) == upper_pdf
    assert cli.validate_document_path(upper_txt) == upper_txt


def test_validate_document_path_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Document file not found"):
        cli.validate_document_path(tmp_path / "missing.pdf")


def test_validate_document_path_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "file.md"
    path.write_text("x", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        cli.validate_document_path(path)


# --- extract_document_pages -----------------------------------------


def test_extract_document_pages_dispatches_pdf_to_extract_pdf(
    tmp_path,
    monkeypatch,
):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF")

    page = make_page(filename="sample.pdf")
    report = make_report(
        filename="sample.pdf",
        extracted_pages=[page],
    )

    called = {}

    def fake_extract_pdf(path, document_id):
        called["path"] = path
        called["document_id"] = document_id
        return report

    monkeypatch.setattr(cli, "extract_pdf", fake_extract_pdf)
    monkeypatch.setattr(
        cli,
        "extract_txt",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError),
    )

    result = cli.extract_document_pages(
        pdf,
        document_id="doc1",
    )

    assert result == [page]
    assert called["path"] == pdf
    assert called["document_id"] == "doc1"


def test_extract_document_pages_dispatches_txt_to_extract_txt(
    tmp_path,
    monkeypatch,
):
    txt = tmp_path / "sample.txt"
    txt.write_text("text", encoding="utf-8")

    page = make_page(filename="sample.txt")

    called = {}

    def fake_extract_txt(path, document_id):
        called["path"] = path
        called["document_id"] = document_id
        return page

    monkeypatch.setattr(cli, "extract_txt", fake_extract_txt)
    monkeypatch.setattr(
        cli,
        "extract_pdf",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError),
    )

    result = cli.extract_document_pages(
        txt,
        document_id="doc1",
    )

    assert result == [page]
    assert called["path"] == txt
    assert called["document_id"] == "doc1"


def test_extract_document_pages_rejects_pdf_with_no_extractable_pages(
    tmp_path,
    monkeypatch,
):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF")

    report = make_report(
        filename="sample.pdf",
        extracted_pages=[],
        skipped_pages=[1],
        status="failure",
    )

    monkeypatch.setattr(cli, "extract_pdf", lambda *args, **kwargs: report)

    with pytest.raises(ValueError, match="No extractable text"):
        cli.extract_document_pages(pdf, document_id="doc1")


# --- build_chunks ----------------------------------------------------


def test_build_chunks_called_for_each_page(monkeypatch):
    tokenizer = object()
    pages = [
        make_page(page_number=1, text="one"),
        make_page(page_number=2, text="two"),
    ]
    calls = []

    def fake_chunk_page(*, page, tokenizer, chunk_size, overlap):
        calls.append(
            {
                "page": page,
                "tokenizer": tokenizer,
                "chunk_size": chunk_size,
                "overlap": overlap,
            }
        )
        return [
            make_chunk(
                chunk_id=f"c{page.page_number}",
                page_number=page.page_number,
            )
        ]

    monkeypatch.setattr(cli, "chunk_page", fake_chunk_page)

    chunks = cli.build_chunks(pages, tokenizer)

    assert len(calls) == 2
    assert calls[0]["page"] is pages[0]
    assert calls[1]["page"] is pages[1]
    assert calls[0]["tokenizer"] is tokenizer
    assert calls[0]["chunk_size"] == cli.CHUNK_SIZE
    assert calls[0]["overlap"] == cli.CHUNK_OVERLAP
    assert [chunk.chunk_id for chunk in chunks] == ["c1", "c2"]


# --- build_retriever -------------------------------------------------


def test_build_retriever_embeds_corpus_once_and_passes_chunks_embeddings(
    monkeypatch,
):
    chunks = [
        make_chunk(chunk_id="c1"),
        make_chunk(chunk_id="c2"),
    ]
    embedder = FakeEmbedder()
    captured = {}

    class FakeDenseRetriever:
        def __init__(self, *, chunks, embeddings):
            captured["chunks"] = chunks
            captured["embeddings"] = embeddings

    monkeypatch.setattr(cli, "DenseRetriever", FakeDenseRetriever)

    retriever = cli.build_retriever(chunks, embedder)

    assert isinstance(retriever, FakeDenseRetriever)
    assert len(embedder.encode_calls) == 1
    assert embedder.encode_calls[0] == chunks
    assert captured["chunks"] == chunks
    assert [e.chunk_id for e in captured["embeddings"]] == ["c1", "c2"]
    assert len(embedder.encode_calls) == 1


# --- run_interactive_loop -------------------------------------------


def make_answer():
    return Answer(
        answer="Supported answer.",
        status="answered",
        citations=(
            SourceCitation(
                source_id="S1",
                chunk_id="c1",
                document_id="doc1",
                filename="sample.pdf",
                page_number=1,
            ),
        ),
    )


def test_run_interactive_loop_processes_multiple_questions_and_skips_empty(
    monkeypatch,
):
    retriever = FakeRetriever()
    embedder = FakeEmbedder()
    answer_generator = object()
    answer = make_answer()
    printed = []
    generated = []

    inputs = ["  first  ", "", "   ", "second", "quit"]

    def fake_input(prompt):
        return inputs.pop(0)

    def fake_generate_answer(question, context, generator):
        generated.append((question, context, generator))
        return answer

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(cli, "generate_answer", fake_generate_answer)
    monkeypatch.setattr(cli, "print_answer", lambda ans: printed.append(ans))

    cli.run_interactive_loop(
        retriever=retriever,
        embedder=embedder,
        answer_generator=answer_generator,
    )

    assert embedder.query_calls == ["first", "second"]
    assert len(retriever.search_calls) == 2
    assert retriever.search_calls[0]["top_k"] == cli.TOP_K
    assert [g[0] for g in generated] == ["first", "second"]
    assert printed == [answer, answer]

    # Empty questions do not reach retrieval/generation.
    assert "   " not in embedder.query_calls


def test_run_interactive_loop_exits_on_exit_and_quit(monkeypatch):
    retriever = FakeRetriever()
    embedder = FakeEmbedder()

    for exit_word in ("exit", "quit", "EXIT", "Quit"):
        called = []
        monkeypatch.setattr("builtins.input", lambda prompt, w=exit_word: w)
        monkeypatch.setattr(cli, "generate_answer", lambda *args, **kwargs: called.append(1))

        cli.run_interactive_loop(
            retriever=retriever,
            embedder=embedder,
            answer_generator=object(),
        )

        assert called == []


def test_run_interactive_loop_handles_eof(monkeypatch):
    retriever = FakeRetriever()
    embedder = FakeEmbedder()

    def fake_input(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)

    cli.run_interactive_loop(
        retriever=retriever,
        embedder=embedder,
        answer_generator=object(),
    )

    assert retriever.search_calls == []


def test_run_interactive_loop_handles_keyboard_interrupt(monkeypatch):
    retriever = FakeRetriever()
    embedder = FakeEmbedder()

    def fake_input(prompt):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fake_input)

    # Should not propagate.
    cli.run_interactive_loop(
        retriever=retriever,
        embedder=embedder,
        answer_generator=object(),
    )

    assert retriever.search_calls == []


def test_run_interactive_loop_does_not_rebuild_index(monkeypatch):
    retriever = FakeRetriever()
    embedder = FakeEmbedder()
    answer = make_answer()

    inputs = ["one", "two", "quit"]
    monkeypatch.setattr("builtins.input", lambda prompt: inputs.pop(0))
    monkeypatch.setattr(cli, "generate_answer", lambda *args, **kwargs: answer)
    monkeypatch.setattr(cli, "print_answer", lambda ans: None)

    # No model/index construction is invoked inside the loop.
    monkeypatch.setattr(cli, "BGEEmbedder", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(cli, "DenseRetriever", lambda *a, **k: (_ for _ in ()).throw(AssertionError))

    cli.run_interactive_loop(
        retriever=retriever,
        embedder=embedder,
        answer_generator=object(),
    )

    assert len(retriever.search_calls) == 2
    assert retriever.search_calls[0]["query_vector"] == retriever.search_calls[1]["query_vector"]


def test_run_interactive_loop_uses_generated_answer_and_displays_citations(
    monkeypatch,
):
    retriever = FakeRetriever()
    embedder = FakeEmbedder()
    answer_generator = object()
    answer = make_answer()
    printed = []
    contexts = []

    inputs = ["question", "quit"]
    monkeypatch.setattr("builtins.input", lambda prompt: inputs.pop(0))
    monkeypatch.setattr(
        cli,
        "generate_answer",
        lambda question, context, generator: (
            contexts.append(context) or answer
        ),
    )
    monkeypatch.setattr(cli, "print_answer", lambda ans: printed.append(ans))

    cli.run_interactive_loop(
        retriever=retriever,
        embedder=embedder,
        answer_generator=answer_generator,
    )

    assert printed == [answer]
    assert answer.answer == "Supported answer."
    assert answer.status == "answered"
    assert answer.citations[0].filename == "sample.pdf"
    assert answer.citations[0].page_number == 1


# --- main ------------------------------------------------------------


def test_main_pipeline_orchestration(tmp_path, monkeypatch):
    document = tmp_path / "sample.txt"
    document.write_text("text", encoding="utf-8")

    page = make_page(filename="sample.txt")
    chunk = make_chunk(filename="sample.txt")
    retriever = FakeRetriever()
    embedder = FakeEmbedder()
    fake_groq = object()
    tokenizer = object()

    extract_called = {}
    chunk_called = {}
    build_called = {}
    run_called = {}
    groq_called = {}
    embedder_created = []

    def fake_extract_document_pages(path, document_id):
        extract_called["path"] = path
        extract_called["document_id"] = document_id
        return [page]

    def fake_chunk_page(*, page, tokenizer, chunk_size, overlap):
        chunk_called["page"] = page
        chunk_called["tokenizer"] = tokenizer
        return [chunk]

    def fake_build_retriever(chunks, embedder):
        build_called["chunks"] = chunks
        build_called["embedder"] = embedder
        return retriever

    def fake_run_interactive_loop(**kwargs):
        run_called.update(kwargs)

    def fake_embedder_factory(*, batch_size):
        embedder_created.append(batch_size)
        return embedder

    def fake_from_env(*args, **kwargs):
        groq_called["called"] = True
        return fake_groq

    monkeypatch.setattr(cli, "extract_document_pages", fake_extract_document_pages)
    monkeypatch.setattr(cli, "BGETokenizer", lambda: tokenizer)
    monkeypatch.setattr(cli, "BGEEmbedder", fake_embedder_factory)
    monkeypatch.setattr(cli, "chunk_page", fake_chunk_page)
    monkeypatch.setattr(cli, "build_retriever", fake_build_retriever)
    monkeypatch.setattr(cli, "run_interactive_loop", fake_run_interactive_loop)
    monkeypatch.setattr(cli.GroqAnswerGenerator, "from_env", fake_from_env)

    result = cli.main([str(document)])

    assert result == 0
    assert extract_called["path"] == document
    assert extract_called["document_id"].startswith("doc_")
    assert chunk_called["page"] == page
    assert chunk_called["tokenizer"] is tokenizer
    assert build_called["chunks"] == [chunk]
    assert build_called["embedder"] is embedder
    assert embedder_created == [cli.BATCH_SIZE]
    assert groq_called["called"] is True
    assert run_called["retriever"] is retriever
    assert run_called["embedder"] is embedder
    assert run_called["answer_generator"] is fake_groq
    assert run_called["top_k"] == cli.TOP_K


def test_main_missing_document_returns_1(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(cli, "BGEEmbedder", lambda *a, **k: called.append(1))
    monkeypatch.setattr(cli.GroqAnswerGenerator, "from_env", lambda *a, **k: called.append(1))

    result = cli.main([str(tmp_path / "missing.pdf")])

    assert result == 1
    assert called == []


def test_main_invalid_document_returns_1(tmp_path, monkeypatch):
    document = tmp_path / "file.xyz"
    document.write_text("x", encoding="utf-8")

    called = []
    monkeypatch.setattr(cli, "BGEEmbedder", lambda *a, **k: called.append(1))
    monkeypatch.setattr(cli.GroqAnswerGenerator, "from_env", lambda *a, **k: called.append(1))

    result = cli.main([str(document)])

    assert result == 1
    assert called == []


def test_main_ctrl_c_returns_0(tmp_path, monkeypatch):
    document = tmp_path / "sample.txt"
    document.write_text("text", encoding="utf-8")

    page = make_page(filename="sample.txt")
    chunk = make_chunk(filename="sample.txt")

    monkeypatch.setattr(cli, "extract_document_pages", lambda path, document_id: [page])
    monkeypatch.setattr(cli, "BGETokenizer", lambda: object())
    monkeypatch.setattr(cli, "BGEEmbedder", lambda *, batch_size: FakeEmbedder(batch_size))
    monkeypatch.setattr(cli, "chunk_page", lambda *, page, tokenizer, chunk_size, overlap: [chunk])
    monkeypatch.setattr(cli, "build_retriever", lambda chunks, embedder: FakeRetriever())
    monkeypatch.setattr(cli.GroqAnswerGenerator, "from_env", lambda *a, **k: object())

    def fake_run_interactive_loop(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_interactive_loop", fake_run_interactive_loop)

    result = cli.main([str(document)])

    assert result == 0


def test_print_answer_displays_text_status_and_canonical_citations(capsys):
    answer = Answer(
        answer="Supported answer.",
        status="answered",
        citations=(
            SourceCitation(
                source_id="S1",
                chunk_id="c1",
                document_id="doc1",
                filename="sample.pdf",
                page_number=7,
            ),
        ),
    )

    cli.print_answer(answer)

    output = capsys.readouterr().out

    assert "Answer: Supported answer." in output
    assert "Status: answered" in output
    assert "Citations:" in output
    assert "S1" in output
    assert "sample.pdf" in output
    assert "page 7" in output
    assert "c1" in output


def test_print_answer_with_no_citations_prints_citations_none(capsys):
    answer = Answer(
        answer="Insufficient evidence in the retrieved documents.",
        status="insufficient_evidence",
        citations=(),
    )

    cli.print_answer(answer)

    output = capsys.readouterr().out

    assert "Answer: Insufficient evidence in the retrieved documents." in output
    assert "Status: insufficient_evidence" in output
    assert "Citations: none" in output
