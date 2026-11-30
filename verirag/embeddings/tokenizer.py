from transformers import AutoTokenizer


class BGETokenizer:
    """Tokenizer adapter for BAAI/bge-small-en-v1.5."""

    MODEL_NAME = "BAAI/bge-small-en-v1.5"

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_NAME
        )

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs without special tokens."""

        return self.tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
        )

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back into readable text."""

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
