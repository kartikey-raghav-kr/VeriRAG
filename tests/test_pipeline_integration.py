"""Focused end-to-end tests for the local document QA pipeline."""

from verirag.chunking.fixed_size import chunk_page
from verirag.generation import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    AnswerCandidate,
    AssembledContext,
    SourceCitation,
    assemble_context,
    generate_answer,
)
from verirag.retrieval.dense import DenseRetriever
from verirag.schemas import ChunkRecord, EmbeddingRecord
from verirag.txt_extractor import extract_txt

DOCUMENT_ID = "test-document-001"
EMBEDDING_DIMENSION = DenseRetriever.EMBEDDING_DIMENSION
ANSWER_TEXT = "The sample supports cited, evidence-grounded answers."
QUERY = "What does VeriRAG produce?"


class FakeTokenizer:
    """Deterministic word tokenizer; no Hugging Face downloads."""

    def __init__(self):
        self.words: list[str] = []

    def encode(self, text: str) -> list[int]:
        self.words = text.split()
        return list(range(len(self.words)))

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self.words[token_id] for token_id in token_ids)


class FakeEmbedder:
    """Deterministic 384-d embedder; no model loading."""

    def encode(self, chunks: list[ChunkRecord]) -> list[EmbeddingRecord]:
        return [
            EmbeddingRecord(
                chunk_id=chunk.chunk_id,
                vector=self.vector(),
            )
            for chunk in chunks
        ]

    def encode_query(self, question: str) -> list[float]:
        return self.vector()

    @staticmethod
    def vector() -> list[float]:
        return [1.0] + [0.0] * (EMBEDDING_DIMENSION - 1)


class FakeAnswerGenerator:
    """Return a deterministic answered candidate citing S1."""

    def __init__(self):
        self.calls: list[tuple[str, AssembledContext]] = []

    def generate(
        self,
        question: str,
        context: AssembledContext,
    ) -> AnswerCandidate:
        self.calls.append((question, context))
        return AnswerCandidate(
            answer=ANSWER_TEXT,
            citation_ids=("S1",),
            status="answered",
        )


def test_txt_pipeline_produces_answer_with_correct_source_metadata(tmp_path):
    txt_path = tmp_path / "sample.txt"
    txt_path.write_text(
        "VeriRAG produces evidence-grounded answers with citations.",
        encoding="utf-8",
    )

    page = extract_txt(txt_path, document_id=DOCUMENT_ID)
    chunks = chunk_page(
        page=page,
        tokenizer=FakeTokenizer(),
        chunk_size=512,
        overlap=50,
    )

    assert len(chunks) == 1
    chunk = chunks[0]

    embedder = FakeEmbedder()
    retriever = DenseRetriever(
        chunks=chunks,
        embeddings=embedder.encode(chunks),
    )

    results = retriever.search(
        embedder.encode_query(QUERY),
        top_k=5,
    )
    context = assemble_context(results, max_passages=5)

    generator = FakeAnswerGenerator()
    answer = generate_answer(QUERY, context, generator)

    assert answer.status == "answered"
    assert answer.answer == ANSWER_TEXT
    assert len(generator.calls) == 1

    assert len(answer.citations) == 1
    citation: SourceCitation = answer.citations[0]

    assert citation.source_id == "S1"
    assert citation.filename == "sample.txt"
    assert citation.document_id == DOCUMENT_ID
    assert citation.page_number == 1
    assert citation.chunk_id == chunk.chunk_id
    assert citation.chunk_id == f"{DOCUMENT_ID}_p1_c1"

    # Context passed to the generator preserves the original chunk metadata.
    passed_context = generator.calls[0][1]
    assert passed_context.passages[0].chunk is chunk
    assert passed_context.passages[0].chunk.text == chunk.text
    assert passed_context.passages[0].filename == "sample.txt"
    assert passed_context.passages[0].document_id == DOCUMENT_ID
    assert passed_context.passages[0].page_number == 1
    assert passed_context.passages[0].chunk_id == chunk.chunk_id


def test_unsupported_question_with_no_retrieval_results_abstains_without_calling_generator():
    retriever = DenseRetriever(chunks=[], embeddings=[])
    embedder = FakeEmbedder()

    results = retriever.search(
        embedder.encode_query("What is not in any document?"),
        top_k=5,
    )
    assert results == []

    context = assemble_context(results, max_passages=5)
    assert context.has_evidence is False
    assert context.passages == ()

    generator = FakeAnswerGenerator()
    answer = generate_answer(
        "What is not in any document?",
        context,
        generator,
    )

    assert answer.status == "insufficient_evidence"
    assert answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert answer.answer == "Insufficient evidence in the retrieved documents."
    assert answer.citations == ()
    assert generator.calls == []
