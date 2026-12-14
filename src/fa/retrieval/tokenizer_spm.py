"""XLM-RoBERTa token ids (multilingual-e5 family) from the SentencePiece model file.

Replaces `tokenizers`, which needs about 280 MB to load this vocabulary (docs/decisions/0007).
"""

import re
from pathlib import Path

import sentencepiece as spm

BOS_ID, PAD_ID, EOS_ID, UNK_ID, MASK_ID = 0, 1, 2, 3, 250001
# Hugging Face matches these in the raw text, before SentencePiece sees it.
SPECIAL_TOKENS = {
    "<s>": BOS_ID,
    "<pad>": PAD_ID,
    "</s>": EOS_ID,
    "<unk>": UNK_ID,
    "<mask>": MASK_ID,
}
_SPECIAL = re.compile("(" + "|".join(map(re.escape, SPECIAL_TOKENS)) + ")")


class SpmTokenizer:
    def __init__(self, model_file: Path, max_length: int = 512) -> None:
        self.processor = spm.SentencePieceProcessor(model_file=str(model_file))
        self.max_length = max_length

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for i, part in enumerate(_SPECIAL.split(text)):
            if i % 2:
                ids.append(SPECIAL_TOKENS[part])
            elif part:
                # fairseq layout: SentencePiece ids are shifted by one, its <unk> (0) is 3
                ids += [UNK_ID if j == 0 else j + 1 for j in self.processor.encode(part)]
        return [BOS_ID, *ids[: self.max_length - 2], EOS_ID]
