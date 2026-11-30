from unittest.mock import MagicMock, patch

from verirag.embeddings.tokenizer import BGETokenizer


@patch("verirag.embeddings.tokenizer.AutoTokenizer.from_pretrained")
def test_bge_tokenizer_loads_correct_model(mock_from_pretrained):
    BGETokenizer()

    mock_from_pretrained.assert_called_once_with(
        "BAAI/bge-small-en-v1.5"
    )


@patch("verirag.embeddings.tokenizer.AutoTokenizer.from_pretrained")
def test_encode_does_not_add_special_tokens(mock_from_pretrained):
    fake_tokenizer = MagicMock()
    fake_tokenizer.encode.return_value = [101, 202, 303]

    mock_from_pretrained.return_value = fake_tokenizer

    tokenizer = BGETokenizer()
    result = tokenizer.encode("VeriRAG uses BGE.")

    assert result == [101, 202, 303]

    fake_tokenizer.encode.assert_called_once_with(
        "VeriRAG uses BGE.",
        add_special_tokens=False,
        truncation=False,
    )


@patch("verirag.embeddings.tokenizer.AutoTokenizer.from_pretrained")
def test_decode_skips_special_tokens(mock_from_pretrained):
    fake_tokenizer = MagicMock()
    fake_tokenizer.decode.return_value = "verirag uses bge"

    mock_from_pretrained.return_value = fake_tokenizer

    tokenizer = BGETokenizer()
    result = tokenizer.decode([101, 202, 303])

    assert result == "verirag uses bge"

    fake_tokenizer.decode.assert_called_once_with(
        [101, 202, 303],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


@patch("verirag.embeddings.tokenizer.AutoTokenizer.from_pretrained")
def test_long_text_is_not_truncated(mock_from_pretrained):
    fake_tokenizer = MagicMock()
    fake_tokenizer.encode.side_effect = (
        lambda text, add_special_tokens, truncation: list(range(1200))
    )
    mock_from_pretrained.return_value = fake_tokenizer

    tokenizer = BGETokenizer()
    result = tokenizer.encode("word " * 1200)

    assert len(result) == 1200
    fake_tokenizer.encode.assert_called_once()
    kwargs = fake_tokenizer.encode.call_args.kwargs
    assert kwargs["add_special_tokens"] is False
    assert kwargs["truncation"] is False
