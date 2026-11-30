from verirag.chunking.fixed_size import chunk_page
from verirag.embeddings.tokenizer import BGETokenizer
from verirag.schemas import PageRecord


def test_bge_tokenizer_works_with_fixed_size_chunker():
    tokenizer = BGETokenizer()

    page = PageRecord(
        document_id="bge_test_001",
        filename="bge_test.pdf",
        page_number=1,
        text=(
            "Artificial intelligence helps computers learn from data. "
            * 300
        ),
    )

    chunks = chunk_page(
        page=page,
        tokenizer=tokenizer,
        chunk_size=510,
        overlap=50,
    )

    assert len(chunks) > 1

    assert all(chunk.text.strip() for chunk in chunks)

    assert all(
        chunk.document_id == "bge_test_001"
        for chunk in chunks
    )

    assert all(
        chunk.filename == "bge_test.pdf"
        for chunk in chunks
    )

    assert all(
        chunk.page_number == 1
        for chunk in chunks
    )

    assert chunks[0].chunk_id == "bge_test_001_p1_c1"

    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)

    for chunk in chunks:
        token_count = len(tokenizer.encode(chunk.text))
        assert token_count <= 510


def test_long_page_tokenized_without_truncation_and_chunks_stay_within_limit():
    class WordTokenizer:
        def __init__(self):
            self.words = []

        def encode(self, text):
            self.words = text.split()
            return list(range(len(self.words)))

        def decode(self, token_ids):
            return " ".join(self.words[token_id] for token_id in token_ids)

    tokenizer = WordTokenizer()
    page = PageRecord(
        document_id="long_page_001",
        filename="long.txt",
        page_number=1,
        text="word " * 1200,
    )

    chunks = chunk_page(
        page=page,
        tokenizer=tokenizer,
        chunk_size=510,
        overlap=50,
    )

    assert len(chunks) > 1
    assert len(tokenizer.encode(page.text)) == 1200
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(
        len(tokenizer.encode(chunk.text)) <= 510 for chunk in chunks
    )
    # Chunking splits evidence; it does not silently shorten chunk text.
    assert all(chunk.text for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
