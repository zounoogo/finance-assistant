# %% [markdown]
# Fine-tune `intfloat/multilingual-e5-small` on Sujet-Financial-RAG-FR. See docs/kaggle.md.
# The test split is never loaded here: the best checkpoint is chosen on validation.

# %%
# !pip install -q "sentence-transformers[train]==5.7.0"

# %%
import hashlib
import json
import shutil
import unicodedata
from pathlib import Path

import sentence_transformers
import torch
from datasets import Dataset, load_dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers
from transformers import set_seed

SEED = 42
BASE_MODEL = "intfloat/multilingual-e5-small"
BASE_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DATASET = "sujet-ai/Sujet-Financial-RAG-FR-Dataset"
DATASET_REVISION = "f7989b95124956842c12d02a68f2b1fc804e5d58"
EPOCHS = 2
BATCH_SIZE = 64  # 128 runs out of memory on a T4; lower it further if needed
LEARNING_RATE = 2e-5
OUTPUT = Path("/kaggle/working/output")
DOC_ID_LENGTH = 16
VAL_PERCENT = 5


# %%
# Copied verbatim from src/fa/data/ (tests/test_kaggle.py checks that the copies are identical).
def normalize_text(text: str) -> str:
    """NFC-normalise and collapse every run of whitespace to a single space."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def doc_id(normalized_text: str) -> str:
    """Stable id of an already normalised passage: first 16 hex chars of its sha1."""
    return hashlib.sha1(normalized_text.encode("utf-8")).hexdigest()[:DOC_ID_LENGTH]


def is_val_passage(passage_id: str, val_percent: int = VAL_PERCENT) -> bool:
    """True if the passage (and therefore every question about it) belongs to validation."""
    return int(hashlib.sha1(passage_id.encode("utf-8")).hexdigest(), 16) % 100 < val_percent


# %%
set_seed(SEED)
dataset = load_dataset(DATASET, revision=DATASET_REVISION)
assert len(dataset["train"]) == 28_880 and len(dataset["test"]) == 1_209

corpus, pairs = {}, []
for split in ("train", "test"):  # test contexts only fill the corpus, as in data preparation
    for row in dataset[split]:
        question, context = normalize_text(row["question"]), normalize_text(row["context"])
        if not question or not context:
            continue
        passage_id = doc_id(context)
        corpus[passage_id] = context
        if split == "train":
            pairs.append((question, passage_id))

train = [(q, p) for q, p in pairs if not is_val_passage(p)]
val = [(q, p) for q, p in pairs if is_val_passage(p)]
print(f"corpus {len(corpus)}, train pairs {len(train)}, val queries {len(val)}")
assert (len(corpus), len(train), len(val)) == (1495, 27470, 1410)

# %%
train_dataset = Dataset.from_dict(
    {
        "anchor": [f"query: {q}" for q, _ in train],
        "positive": [f"passage: {corpus[p]}" for _, p in train],
    }
)
evaluator = InformationRetrievalEvaluator(
    queries={f"q{i}": q for i, (q, _) in enumerate(val)},
    corpus=corpus,
    relevant_docs={f"q{i}": {p} for i, (_, p) in enumerate(val)},
    query_prompt="query: ",
    corpus_prompt="passage: ",
    mrr_at_k=[10],
    ndcg_at_k=[10],
    precision_recall_at_k=[10, 100],
    name="sujet_val",
)
model = SentenceTransformer(BASE_MODEL, revision=BASE_REVISION)
model.max_seq_length = 512
base_metrics = evaluator(model)

# %%
steps = EPOCHS * (len(train) // BATCH_SIZE)
args = SentenceTransformerTrainingArguments(
    output_dir="/kaggle/working/checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    warmup_steps=steps // 10,
    fp16=torch.cuda.is_available(),
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_sujet_val_cosine_ndcg@10",
    greater_is_better=True,
    save_total_limit=1,
    seed=SEED,
    report_to="none",
)
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=losses.MultipleNegativesRankingLoss(model),
    evaluator=evaluator,
)
trainer.train()

# %%
model_dir = OUTPUT / "e5-small-sujet-ft"
model.save_pretrained(str(model_dir))
config = {
    "base_model": BASE_MODEL,
    "base_revision": BASE_REVISION,
    "dataset": DATASET,
    "dataset_revision": DATASET_REVISION,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "warmup_steps": steps // 10,
    "seed": SEED,
    "sentence_transformers": sentence_transformers.__version__,
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
}
(model_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
metrics = {"base": base_metrics, "finetuned": evaluator(model), "log": trainer.state.log_history}
(model_dir / "val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
shutil.make_archive(str(OUTPUT / "e5-small-sujet-ft"), "zip", model_dir)
print(json.dumps({k: metrics[k] for k in ("base", "finetuned")}, indent=2))
