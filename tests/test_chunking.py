
import pytest

from verirag.chunking.fixed_size import chunk_page
from verirag.schemas import PageRecord


class FakeTokenizer:
    """Test tokenizer that treats each word as one token."""

    def __init__(self):
        self.words = []

    def encode(self, text: str) -> list[int]:
        self.words = text.split()
        return list(range(len(self.words)))

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(self.words[token_id] for token_id in token_ids)


@pytest.fixture
def sample_page():
    return PageRecord(
        document_id="doc_001",
        filename="research.pdf",
        page_number=3,
        text=" ".join(f"word_{i}" for i in range(1000)),
    )


def test_chunk_page_creates_expected_chunks(sample_page):
    tokenizer = FakeTokenizer()

    chunks = chunk_page(
        page=sample_page,
        tokenizer=tokenizer,
        chunk_size=512,
        overlap=50,
    )

    assert len(chunks) == 3

    assert len(chunks[0].text.split()) == 512
    assert len(chunks[1].text.split()) == 512
    assert len(chunks[2].text.split()) == 76

    assert chunks[0].text.split()[0] == "word_0"
    assert chunks[0].text.split()[-1] == "word_511"
    assert chunks[1].text.split()[0] == "word_462"
    assert chunks[2].text.split()[0] == "word_924"

    assert len({chunk.chunk_id for chunk in chunks}) == 3


def test_chunk_metadata_is_preserved(sample_page):
    chunks = chunk_page(sample_page, FakeTokenizer())

    assert chunks[0].document_id == "doc_001"
    assert chunks[0].filename == "research.pdf"
    assert chunks[0].page_number == 3
    assert chunks[0].chunk_id == "doc_001_p3_c1"


def test_chunk_overlap_is_preserved(sample_page):
    chunks = chunk_page(
        sample_page,
        FakeTokenizer(),
        chunk_size=512,
        overlap=50,
    )

    first_tokens = chunks[0].text.split()
    second_tokens = chunks[1].text.split()

    assert first_tokens[-50:] == second_tokens[:50]


def test_invalid_chunk_size():
    page = PageRecord(
        document_id="doc_001",
        filename="research.pdf",
        page_number=1,
        text="sample text",
    )

    with pytest.raises(ValueError):
        chunk_page(page, FakeTokenizer(), chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size():
    page = PageRecord(
        document_id="doc_001",
        filename="research.pdf",
        page_number=1,
        text="sample text",
    )

    with pytest.raises(ValueError):
        chunk_page(page, FakeTokenizer(), chunk_size=10, overlap=10)


def test_short_page_creates_one_chunk():
    page = PageRecord(
        document_id="doc_001",
        filename="short.pdf",
        page_number=1,
        text="This page has only a few words.",
    )

    chunks = chunk_page(page, FakeTokenizer())

    assert len(chunks) == 1
    assert chunks[0].text == page.text


def test_exact_chunk_size_creates_one_chunk():
    page = PageRecord(
        document_id="doc_001",
        filename="exact.pdf",
        page_number=1,
        text=" ".join(f"word_{i}" for i in range(512)),
    )

    chunks = chunk_page(page, FakeTokenizer())

    assert len(chunks) == 1
    assert len(chunks[0].text.split()) == 512


def test_empty_tokenizer_output_returns_no_chunks():
    class EmptyTokenizer:
        def encode(self, text: str) -> list[int]:
            return []

        def decode(self, token_ids: list[int]) -> str:
            return ""

    page = PageRecord(
        document_id="doc_001",
        filename="empty.pdf",
        page_number=1,
        text="Some text that produces no tokens.",
    )

    chunks = chunk_page(page, EmptyTokenizer())

    assert chunks == []


def test_negative_overlap_is_rejected():
    page = PageRecord(
        document_id="doc_001",
        filename="research.pdf",
        page_number=1,
        text="Sample text.",
    )

    with pytest.raises(ValueError):
        chunk_page(page, FakeTokenizer(), chunk_size=10, overlap=-1)


def test_empty_decoded_chunk_raises_error():
    class InvalidTokenizer:
        def encode(self, text: str) -> list[int]:
            return [1, 2, 3]

        def decode(self, token_ids: list[int]) -> str:
            return "   "

    page = PageRecord(
        document_id="doc_001",
        filename="research.pdf",
        page_number=1,
        text="Some text.",
    )

    with pytest.raises(ValueError, match="empty chunk"):
        chunk_page(page, InvalidTokenizer())

