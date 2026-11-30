
from sentence_transformers import SentenceTransformer

from verirag.schemas import ChunkRecord, EmbeddingRecord


BGE_MAX_TOKENS = 512
BGE_SPECIAL_TOKEN_RESERVE = 2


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

        tokenizer = find_bge_tokenizer(self.model)

        for chunk in chunks:
            validate_bge_text_token_limit(
                chunk.text,
                tokenizer,
                context=f"Chunk {chunk.chunk_id}",
            )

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
        validate_bge_text_token_limit(
            formatted_query,
            find_bge_tokenizer(self.model),
            context="Query plus BGE query instruction",
        )

        vector = self.model.encode(
            [formatted_query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]

        return vector.tolist()


def _underlying_tokenizer(obj):
    """Return an actual tokenizer object, not a model's encode method."""

    if obj is None:
        return None

    nested = getattr(obj, "tokenizer", None)

    if nested is not None and hasattr(nested, "encode"):
        return nested

    if hasattr(obj, "encode"):
        return obj

    return None


def find_bge_tokenizer(model):
    """Find the tokenizer already loaded by SentenceTransformer; load nothing."""

    first_module = getattr(model, "_first_module", None)

    if callable(first_module):
        first_module = first_module()

    candidates = [
        getattr(model, "tokenizer", None),
        getattr(getattr(model, "model", None), "tokenizer", None),
        getattr(first_module, "tokenizer", None),
        first_module,
        model,
    ]

    for candidate in candidates:
        tokenizer = _underlying_tokenizer(candidate)

        if tokenizer is not None and not hasattr(tokenizer, "encode_query"):
            return tokenizer

    return None


def _token_limit(tokenizer) -> int:
    """Use BGE's 512 limit, honoring a smaller tokenizer limit."""

    limit = BGE_MAX_TOKENS
    model_limit = getattr(tokenizer, "model_max_length", None)

    if isinstance(model_limit, int) and not isinstance(model_limit, bool):
        if model_limit > 0:
            limit = min(limit, model_limit)

    return limit


def count_bge_tokens(text: str, tokenizer) -> int:
    """Count complete text tokens including special tokens; never truncate."""

    actual = _underlying_tokenizer(tokenizer) or tokenizer

    if actual is None:
        return len(text.split()) + BGE_SPECIAL_TOKEN_RESERVE

    try:
        encoded = actual.encode(
            text,
            add_special_tokens=True,
            truncation=False,
        )
    except TypeError:
        try:
            encoded = actual.encode(text, add_special_tokens=True)
        except TypeError:
            try:
                encoded = actual.encode(text)
            except AttributeError:
                return len(text.split()) + BGE_SPECIAL_TOKEN_RESERVE
            return len(encoded) + BGE_SPECIAL_TOKEN_RESERVE
        except AttributeError:
            return len(text.split()) + BGE_SPECIAL_TOKEN_RESERVE
    except AttributeError:
        return len(text.split()) + BGE_SPECIAL_TOKEN_RESERVE

    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()

    try:
        return len(encoded)
    except TypeError:
        return len(text.split()) + BGE_SPECIAL_TOKEN_RESERVE


def validate_bge_text_token_limit(
    text: str,
    tokenizer,
    *,
    context: str,
) -> None:
    """Reject BGE input overflow before model inference; no truncation."""

    if tokenizer is None:
        return

    token_count = count_bge_tokens(text, tokenizer)
    limit = _token_limit(_underlying_tokenizer(tokenizer) or tokenizer)

    if token_count > limit:
        raise ValueError(
            f"{context} has {token_count} tokens including special tokens; "
            f"maximum is {limit}. Refusing silent truncation; re-chunk or "
            "shorten the input. Original text and citations were not modified."
        )
