"""Load the served artifacts (profile "demo") into a SearchService. No torch.

Layout of the artifacts directory: `encoder/`, then per corpus `bm25/`, `dense.faiss` and
`passages.sqlite` (built by pipelines/build_artifacts.py).
"""

from pathlib import Path

from fa.retrieval.bm25 import BM25Index
from fa.retrieval.dense import DenseRetriever, load_index
from fa.retrieval.encoder_onnx import OnnxEncoder
from fa.retrieval.service import CorpusResources, SearchService
from fa.retrieval.store import PassageStore
from fa.settings import Settings

DENSE_FILE = "dense.faiss"
STORE_FILE = "passages.sqlite"
BM25_DIR = "bm25"


def load_service(settings: Settings) -> SearchService:
    if settings.encoder.type != "onnx":
        raise ValueError("serving needs the demo profile: set PROFILE=demo")
    root: Path = settings.artifacts_dir
    encoder = OnnxEncoder(root / settings.encoder.model, settings.encoder.max_length)
    corpora = {}
    for corpus in settings.corpora:
        store = PassageStore(root / corpus / STORE_FILE)
        dense = DenseRetriever(encoder, load_index(root / corpus / DENSE_FILE), store.doc_ids())
        bm25 = BM25Index.load(root / corpus / BM25_DIR, mmap=True)
        corpora[corpus] = CorpusResources(bm25, dense, store)
    return SearchService(corpora, settings.rrf_k, settings.top_k_candidates)
