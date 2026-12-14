from pathlib import Path

import pytest
import sentencepiece as spm

from fa.retrieval.tokenizer_spm import BOS_ID, EOS_ID, MASK_ID, SpmTokenizer

ENCODER = Path("artifacts/serve/encoder")


@pytest.fixture(scope="module")
def model_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("spm")
    corpus = folder / "corpus.txt"
    corpus.write_text("the bank rate\nle taux de la banque\n" * 50, encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(folder / "tiny"),
        vocab_size=40,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    return folder / "tiny.model"


def test_ids_are_shifted_and_wrapped(model_file: Path) -> None:
    tokenizer = SpmTokenizer(model_file)
    raw = spm.SentencePieceProcessor(model_file=str(model_file)).encode("the bank")
    assert tokenizer.encode("the bank") == [BOS_ID, *(j + 1 for j in raw), EOS_ID]


def test_special_tokens_and_truncation(model_file: Path) -> None:
    assert MASK_ID in SpmTokenizer(model_file).encode("the <mask> rate")
    ids = SpmTokenizer(model_file, max_length=5).encode("the bank rate " * 20)
    assert len(ids) == 5
    assert ids[-1] == EOS_ID


@pytest.mark.ml
def test_query_ids_match_hugging_face() -> None:
    from pipelines.export_onnx import QUERY_SPLITS, tokenizer_mismatches

    if not (ENCODER / "sentencepiece.bpe.model").is_file():
        pytest.skip("run pipelines/export_onnx.py first")
    report = tokenizer_mismatches(ENCODER, Path("data"))
    for name in QUERY_SPLITS:
        assert report[name]["different"] == 0, name
