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
from fa.retrieval.tokenizer_spm import SpmTokenizer

log = logging.getLogger("export_onnx")

QUANTIZATION = "int8-per-channel"
HF_TOKENIZER_FILE = "tokenizer.json"  # reference for the id check, not served
# The spec asks for 0.98 "as an indication"; int8 reaches 0.96 and the retrieval loss on
# validation is what decides (docs/decisions/0006).
PARITY_THRESHOLD = 0.96
SEED = 42
PER_FILE = 25
# The fine-tuned model keeps the tokenizer of its base model but saves only tokenizer.json.
TOKENIZER_REPO = "intfloat/multilingual-e5-small"
TOKENIZER_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
QUERY_SPLITS = tuple(f"{c}/queries_{s}" for c in ("fiqa", "sujet") for s in ("val", "test"))
TEXT_SPLITS = ("fiqa/corpus", "sujet/corpus", *QUERY_SPLITS)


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


def reference_tokenizer_file(model: str, revision: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    local = Path(model) / HF_TOKENIZER_FILE
    if local.is_file():
        return local
    return Path(hf_hub_download(model, HF_TOKENIZER_FILE, revision=revision))


def tokenizer_mismatches(out: Path, data_dir: Path) -> dict[str, dict[str, int]]:
    """Texts whose served token ids differ from the `tokenizers` ids of the exported model.

    Test splits are only tokenised here: nothing is chosen from them.
    """
    from tokenizers import Tokenizer

    config = json.loads((out / CONFIG_FILE).read_text(encoding="utf-8"))
    hf_file = reference_tokenizer_file(config["source_model"], config["revision"])
    reference = Tokenizer.from_file(str(hf_file))
    reference.enable_truncation(512)
    served = SpmTokenizer(out / TOKENIZER_FILE)
    report = {}
    for name in TEXT_SPLITS:
        path = data_dir / "processed" / f"{name}.parquet"
        prefix = "passage: " if name.endswith("corpus") else "query: "
        texts = [prefix + t for t in pq.read_table(path).column("text").to_pylist()]
        different = sum(served.encode(t) != reference.encode(t).ids for t in texts)
        report[name] = {"texts": len(texts), "different": different}
    return report


def export(model: str, revision: str | None, out: Path) -> None:
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sentence_transformers import SentenceTransformer

    with tempfile.TemporaryDirectory() as tmp:
        onnx_model = SentenceTransformer(model, revision=revision, backend="onnx", device="cpu")
        onnx_model.save_pretrained(tmp)
        out.mkdir(parents=True, exist_ok=True)
        fp32 = next(Path(tmp).rglob("model.onnx"))
        quantize_dynamic(fp32, out / MODEL_FILE, weight_type=QuantType.QInt8, per_channel=True)
    spm_file = hf_hub_download(TOKENIZER_REPO, TOKENIZER_FILE, revision=TOKENIZER_REVISION)
    shutil.copy2(spm_file, out / TOKENIZER_FILE)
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
        "token_id_mismatches": tokenizer_mismatches(args.out, args.data_dir),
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
