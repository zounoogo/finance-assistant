"""ONNX Runtime encoder of the "demo" profile: sentencepiece + onnxruntime + numpy, no torch.

The model directory holds `model.onnx`, `sentencepiece.bpe.model` and `encoder_config.json`
(written by pipelines/export_onnx.py).
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from fa.retrieval.encoder import prefixes_for
from fa.retrieval.tokenizer_spm import PAD_ID, SpmTokenizer

MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "sentencepiece.bpe.model"
CONFIG_FILE = "encoder_config.json"


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean of the token vectors where mask is 1, then L2 normalisation. (B, T, d) -> (B, d)."""
    weights = mask[..., None].astype(np.float32)
    pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    return (pooled / np.clip(norms, 1e-12, None)).astype(np.float32)


class OnnxEncoder:
    def __init__(self, model_dir: Path, max_length: int = 512, batch_size: int = 32) -> None:
        config = json.loads((model_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        self.source_model: str = config["source_model"]
        self.revision: str | None = config.get("revision")
        self.prefixes = prefixes_for(self.source_model)
        self.batch_size = batch_size
        self.tokenizer = SpmTokenizer(model_dir / TOKENIZER_FILE, max_length)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / MODEL_FILE), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _batch(self, texts: list[str]) -> np.ndarray:
        encoded = [self.tokenizer.encode(t) for t in texts]
        width = max(map(len, encoded))
        ids = np.full((len(encoded), width), PAD_ID, dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, tokens in enumerate(encoded):
            ids[row, : len(tokens)] = tokens
            mask[row, : len(tokens)] = 1
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        return mean_pool(hidden, mask)

    def _encode(self, texts: list[str], kind: str) -> np.ndarray:
        prefixed = [self.prefixes[kind] + t for t in texts]
        size = self.batch_size
        batches = [self._batch(prefixed[i : i + size]) for i in range(0, len(prefixed), size)]
        return np.concatenate(batches)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "query")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage")
