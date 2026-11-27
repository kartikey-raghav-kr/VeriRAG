from sentence_transformers import SentenceTransformer

from verirag.schemas import ChunkRecord, EmbeddingRecord


class BGEEmbedder:
    """Generate normalized embeddings using BAAI/bge-small-en-v1.5."""

    MODEL_NAME = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION = 384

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
        """Convert text chunks into normalized embedding records."""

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

        embeddings = []

        for chunk, vector in zip(chunks, vectors, strict=True):
            embedding = EmbeddingRecord(
                chunk_id=chunk.chunk_id,
                vector=vector.tolist(),
            )

            embeddings.append(embedding)

        return embeddings
