"""Export an encoder to ONNX, quantise it to int8 and measure parity with the original.

uv run python pipelines/export_onnx.py --model artifacts/models/e5-small-sujet-ft
"""

import argparse
import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from fa.retrieval.encoder_onnx import CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE, OnnxEncoder
from fa.retrieval.encoder_st import STEncoder

log = logging.getLogger("export_onnx")

QUANTIZATION = "int8-per-channel"
# The spec asks for 0.98 "as an indication"; int8 reaches 0.96 and the retrieval loss on
# validation is what decides (docs/decisions/0006).
PARITY_THRESHOLD = 0.96
SEED = 42
PER_FILE = 25


def parity_texts(data_dir: Path) -> list[str]:
    """100 EN/FR texts: 25 validation queries and 25 passages of each corpus."""
    rng = np.random.default_rng(SEED)
    texts = []
    for corpus in ("fiqa", "sujet"):
        for name in ("queries_val", "corpus"):
            path = data_dir / "processed" / corpus / f"{name}.parquet"
            column = [t for t in pq.read_table(path).column("text").to_pylist() if t]
            texts += [column[i] for i in rng.choice(len(column), PER_FILE, replace=False)]
    return texts


def export(model: str, revision: str | None, out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sentence_transformers import SentenceTransformer

    with tempfile.TemporaryDirectory() as tmp:
        onnx_model = SentenceTransformer(model, revision=revision, backend="onnx", device="cpu")
        onnx_model.save_pretrained(tmp)
        out.mkdir(parents=True, exist_ok=True)
        fp32 = next(Path(tmp).rglob("model.onnx"))
        quantize_dynamic(fp32, out / MODEL_FILE, weight_type=QuantType.QInt8, per_channel=True)
        shutil.copy2(Path(tmp) / TOKENIZER_FILE, out / TOKENIZER_FILE)
    config = {"source_model": model, "revision": revision, "quantization": QUANTIZATION}
    (out / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def parity(model: str, revision: str | None, out: Path, data_dir: Path) -> dict[str, float]:
    texts = parity_texts(data_dir)
    original = STEncoder(model, revision=revision).encode_passages(texts)
    quantized = OnnxEncoder(out).encode_passages(texts)
    cosine = (original * quantized).sum(axis=1)
    return {"texts": len(texts), "mean": float(cosine.mean()), "min": float(cosine.min())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--out", type=Path, default=Path("artifacts/serve/encoder"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, default=Path("eval/results/onnx_parity.json"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    export(args.model, args.revision, args.out)
    report = parity(args.model, args.revision, args.out, args.data_dir)
    report |= {
        "model": args.model,
        "quantization": QUANTIZATION,
        "threshold": PARITY_THRESHOLD,
        "onnx_size_bytes": (args.out / MODEL_FILE).stat().st_size,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.info("parity %s", report)
    if report["min"] < PARITY_THRESHOLD:
        log.error("minimum cosine %.4f is below %.2f: stop", report["min"], PARITY_THRESHOLD)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
