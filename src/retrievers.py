"""Lexical, dense, hybrid, and reranked retrieval implementations.

Provides a unified `build(chunks)` / `search(queries, k)` interface for:
- Classical lexical baselines: `TfidfRetriever` (1-2 grams) and `BM25Retriever` (BM25Okapi).
- Neural bi-encoders with FAISS: `DenseRetriever` (MiniLM, BGE-small, BGE-base) supporting exact
  `IndexFlatIP` and approximate `IndexHNSWFlat`, embedding caching, and FAISS index save/load.
- Ensemble & reranking: `HybridRetriever` (Reciprocal Rank Fusion) and `RerankRetriever`
  (Cross-Encoder rescoring over top-N candidates).
"""

import collections
import hashlib
import re
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from src.config import MODELS, PROC

TOKEN = re.compile(r"[a-z0-9]+")


def tok(s: str) -> list[str]:
    return [w for w in TOKEN.findall(s.lower()) if w not in ENGLISH_STOP_WORDS]


BGE_Q = "Represent this sentence for searching relevant passages: "
DENSE_MODELS = {
    "minilm": dict(name="sentence-transformers/all-MiniLM-L6-v2", q="", d=""),
    "bge-small": dict(name="BAAI/bge-small-en-v1.5", q=BGE_Q, d=""),
    "bge-base": dict(name="BAAI/bge-base-en-v1.5", q=BGE_Q, d=""),
}

_ST_CACHE: dict[tuple[str, str], SentenceTransformer] = {}


def get_st(name: str, device: str) -> SentenceTransformer:
    cache_key = (name, device)
    if cache_key not in _ST_CACHE:
        _ST_CACHE[cache_key] = SentenceTransformer(name, device=device)
    return _ST_CACHE[cache_key]


class TfidfRetriever:
    def build(self, chunks: pd.DataFrame) -> None:
        self.vec = TfidfVectorizer(
            sublinear_tf=True,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
        )
        self.X = self.vec.fit_transform(chunks.text_idx)

    def search(self, queries: list[str], k: int) -> np.ndarray:
        scores = (self.vec.transform(queries) @ self.X.T).toarray()
        return np.argsort(-scores, axis=1)[:, :k]


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def build(self, chunks: pd.DataFrame) -> None:
        self.bm25 = BM25Okapi([tok(t) for t in chunks.text_idx], k1=self.k1, b=self.b)

    def search(self, queries: list[str], k: int) -> np.ndarray:
        return np.stack([np.argsort(-self.bm25.get_scores(tok(q)))[:k] for q in queries])


class DenseRetriever:
    def __init__(self, key: str, device: str, index_type: str = "flat"):
        self.key = key
        self.device = device
        self.index_type = index_type
        self.cfg = DENSE_MODELS[key]

    def build(self, chunks: pd.DataFrame) -> None:
        self.model = get_st(self.cfg["name"], self.device)
        h = hashlib.md5("\n".join(chunks.text_idx).encode()).hexdigest()[:10]
        cache = PROC / f"emb_{self.key}_{h}.npy"
        if cache.exists():
            emb = np.load(cache)
        else:
            emb = self.model.encode(
                [self.cfg["d"] + t for t in chunks.text_idx],
                batch_size=64,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True,
            ).astype("float32")
            np.save(cache, emb)

        self.emb = emb
        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(emb.shape[1])
        else:
            self.index = faiss.IndexHNSWFlat(emb.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 64
        self.index.add(emb)

    def save_index(self, path: Path | None = None) -> Path:
        out = path or (MODELS / f"faiss_{self.key}_{self.index_type}.faiss")
        faiss.write_index(self.index, str(out))
        return out

    def load_index(self, path: Path) -> None:
        self.model = get_st(self.cfg["name"], self.device)
        self.index = faiss.read_index(str(path))

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self.model.encode(
            [self.cfg["q"] + q for q in queries],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

    def search(self, queries: list[str], k: int) -> np.ndarray:
        return self.index.search(self.encode_queries(queries), k)[1]


class HybridRetriever:
    """Reciprocal Rank Fusion (RRF) łączący dwa retrievery."""

    def __init__(self, a, b, k_rrf: int = 60, depth: int = 100):
        self.a, self.b = a, b
        self.k_rrf, self.depth = k_rrf, depth

    def build(self, chunks: pd.DataFrame) -> None:
        pass

    def search(self, queries: list[str], k: int) -> np.ndarray:
        out = []
        for ra, rb in zip(self.a.search(queries, self.depth), self.b.search(queries, self.depth)):
            scores = collections.defaultdict(float)
            for r, idx in enumerate(ra):
                scores[int(idx)] += 1.0 / (self.k_rrf + r + 1)
            for r, idx in enumerate(rb):
                scores[int(idx)] += 1.0 / (self.k_rrf + r + 1)
            out.append([idx for idx, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]])
        return np.array(out)


class RerankRetriever:
    def __init__(
        self,
        base,
        device: str,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n: int = 20,
    ):
        self.base = base
        self.device = device
        self.model_name = model_name
        self.top_n = top_n

    def build(self, chunks: pd.DataFrame) -> None:
        self.chunks = chunks
        self.ce = CrossEncoder(self.model_name, device=self.device, max_length=512)

    def search(self, queries: list[str], k: int) -> np.ndarray:
        out = []
        for q, cand in zip(queries, self.base.search(queries, self.top_n)):
            pairs = [(q, self.chunks.text_idx.iloc[i]) for i in cand]
            scores = self.ce.predict(pairs, batch_size=32, show_progress_bar=False)
            out.append(cand[np.argsort(-scores)][:k])
        return np.array(out)