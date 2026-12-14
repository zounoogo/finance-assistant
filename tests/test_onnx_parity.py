import json
from pathlib import Path

import pytest

from fa.retrieval.encoder_onnx import OnnxEncoder

ENCODER = Path("artifacts/serve/encoder")
DATA = Path("data")


@pytest.mark.ml
def test_int8_parity_with_sentence_transformers() -> None:
    if not (ENCODER / "model.onnx").is_file():
        pytest.skip("run pipelines/export_onnx.py first")
    from pipelines.export_onnx import PARITY_THRESHOLD, parity

    config = json.loads((ENCODER / "encoder_config.json").read_text(encoding="utf-8"))
    report = parity(config["source_model"], config["revision"], ENCODER, DATA)
    print(report)
    assert report["texts"] == 100
    assert report["min"] >= PARITY_THRESHOLD
    assert OnnxEncoder(ENCODER).source_model == config["source_model"]
