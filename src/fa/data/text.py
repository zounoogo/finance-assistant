"""Text normalisation and stable passage ids (pure Python, importable without pandas)."""

import hashlib
import unicodedata

DOC_ID_LENGTH = 16


def normalize_text(text: str) -> str:
    """NFC-normalise and collapse every run of whitespace to a single space."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def doc_id(normalized_text: str) -> str:
    """Stable id of an already normalised passage: first 16 hex chars of its sha1."""
    return hashlib.sha1(normalized_text.encode("utf-8")).hexdigest()[:DOC_ID_LENGTH]
