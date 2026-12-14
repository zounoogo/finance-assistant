"""Encoder interface and the E5 prefixes, shared by the sentence-transformers and ONNX encoders."""

from typing import Protocol

import numpy as np

E5_PREFIXES = {"query": "query: ", "passage": "passage: "}


class Encoder(Protocol):
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


def prefixes_for(model_name: str) -> dict[str, str]:
    """E5 models need "query: " / "passage: " prefixes; scores drop silently without them."""
    return E5_PREFIXES if "e5" in model_name.lower() else {"query": "", "passage": ""}
