
from dataclasses import dataclass

import numpy as np

from verirag.schemas import ChunkRecord, EmbeddingRecord


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk and its cosine similarity score."""

    chunk: ChunkRecord
    score: float


class DenseRetriever:
    """Retrieve document chunks using dense cosine similarity."""

    EMBEDDING_DIMENSION = 384

    def __init__(
        self,
        chunks: list[ChunkRecord],
        embeddings: list[EmbeddingRecord],
    ):
        self._chunks_by_id = {}

        for chunk in chunks:
            if chunk.chunk_id in self._chunks_by_id:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk.chunk_id}"
                )

            self._chunks_by_id[chunk.chunk_id] = chunk

        embeddings_by_id = {}

        for embedding in embeddings:
            if embedding.chunk_id in embeddings_by_id:
                raise ValueError(
                    f"Duplicate embedding ID: {embedding.chunk_id}"
                )

            embeddings_by_id[embedding.chunk_id] = embedding

        if set(self._chunks_by_id) != set(embeddings_by_id):
            raise ValueError(
                "Chunk IDs and embedding IDs must match exactly."
            )

        self._chunk_ids = list(self._chunks_by_id)

        if not self._chunk_ids:
            self._vectors = np.empty(
                (0, self.EMBEDDING_DIMENSION),
                dtype=np.float32,
            )
            return

        vectors = np.array(
            [
                embeddings_by_id[chunk_id].vector
                for chunk_id in self._chunk_ids
            ],
            dtype=np.float32,
        )

        if vectors.shape != (
            len(self._chunk_ids),
            self.EMBEDDING_DIMENSION,
        ):
            raise ValueError("Invalid embedding matrix dimensions.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain finite values.")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Embedding vectors cannot be zero vectors.")

        self._vectors = vectors / norms[:, np.newaxis]

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Return the top-k chunks ranked by cosine similarity."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not self._chunk_ids:
            return []

        query = np.asarray(query_vector, dtype=np.float32)

        if query.shape != (self.EMBEDDING_DIMENSION,):
            raise ValueError(
                f"Query vector must have {self.EMBEDDING_DIMENSION} dimensions."
            )

        if not np.isfinite(query).all():
            raise ValueError("Query vector must contain finite values.")

        query_norm = np.linalg.norm(query)

        if query_norm == 0:
            raise ValueError("Query vector cannot be a zero vector.")

        normalized_query = query / query_norm

        scores = self._vectors @ normalized_query

        ranked_indices = np.argsort(-scores, kind="stable")[:top_k]

        return [
            RetrievalResult(
                chunk=self._chunks_by_id[self._chunk_ids[index]],
                score=float(scores[index]),
            )
            for index in ranked_indices
        ]
