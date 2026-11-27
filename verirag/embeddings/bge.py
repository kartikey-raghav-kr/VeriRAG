
from sentence_transformers import SentenceTransformer

from verirag.schemas import ChunkRecord, EmbeddingRecord


class BGEEmbedder:
    """Generate normalized embeddings using BAAI/bge-small-en-v1.5."""

    MODEL_NAME = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION = 384
    QUERY_INSTRUCTION = (
        "Represent this sentence for searching relevant passages: "
    )

    def __init__(self, batch_size: int = 8):
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero.")

        self.batch_size = batch_size
        self.model = SentenceTransformer(
            self.MODEL_NAME,
            device="cpu",
        )

    def encode(
        self,
        chunks: list[ChunkRecord],
    ) -> list[EmbeddingRecord]:
        """Convert document chunks into normalized embedding records."""

        if not chunks:
            return []

        texts = [chunk.text for chunk in chunks]

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return [
            EmbeddingRecord(
                chunk_id=chunk.chunk_id,
                vector=vector.tolist(),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

    def encode_query(self, query: str) -> list[float]:
        """Generate a normalized embedding for a search query."""

        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace only.")

        formatted_query = self.QUERY_INSTRUCTION + query.strip()

        vector = self.model.encode(
            [formatted_query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]

        return vector.tolist()
