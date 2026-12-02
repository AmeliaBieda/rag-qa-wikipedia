"""Evaluation metrics for retrieval quality, answer correctness, groundedness, and error taxonomy.

Computes retrieval metrics (`sec_R@k`, `art_R@k`, `ans_R@k`, `MRR@10`, `nDCG@10`) and separate
reader metrics (`contains`, token `F1`, token recall, abstention detection, and lexical context
groundedness), along with helper logic to classify reader failures vs. retrieval misses.
"""

import collections
import math
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.chunking import norm_text


def ndcg_at_k(rels: np.ndarray, k: int, n_rel: int) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, n_rel)))
    return dcg / idcg if idcg else 0.0


def evaluate_retrieval(
    ranked: np.ndarray,
    q: pd.DataFrame,
    chunks: pd.DataFrame,
    ks: tuple[int, ...] = (1, 3, 5, 10),
    kmax: int = 10,
) -> tuple[dict, pd.DataFrame]:
    sec = chunks.sec_id.values
    art = chunks.article.values
    norm = chunks.norm.values
    n_rel = chunks.groupby("sec_id").size().to_dict()

    rows = []
    for row, (_, r) in zip(ranked, q.iterrows()):
        rs = np.where(sec[row] == r.sec_id)[0]
        ra = np.where(art[row] == r.article)[0]
        na = norm_text(str(r.answer))
        ras = np.where([na in norm[i] for i in row])[0] if na else np.array([])
        rels = (sec[row] == r.sec_id).astype(int)
        rows.append(
            dict(
                sec_rank=int(rs[0]) if len(rs) else 99,
                art_rank=int(ra[0]) if len(ra) else 99,
                ans_rank=int(ras[0]) if len(ras) else 99,
                ndcg=ndcg_at_k(rels, kmax, n_rel.get(r.sec_id, 0)),
            )
        )

    pq = pd.DataFrame(rows, index=q.index)
    metrics = {}
    for k in ks:
        metrics[f"sec_R@{k}"] = float((pq.sec_rank < k).mean())
        metrics[f"art_R@{k}"] = float((pq.art_rank < k).mean())
        metrics[f"ans_R@{k}"] = float((pq.ans_rank < k).mean())
    metrics["mrr@10"] = float(np.where(pq.sec_rank < kmax, 1 / (pq.sec_rank + 1), 0).mean())
    metrics["ndcg@10"] = float(pq.ndcg.mean())
    return metrics, pq


def abstained(pred: str) -> bool:
    return bool(re.search(r"(don't|do not|dont) know", pred.lower()))


def score_answer(pred: str, ref: str) -> dict[str, float]:
    p, r = norm_text(pred), norm_text(str(ref))
    pt, rt = p.split(), r.split()
    ns = sum((collections.Counter(pt) & collections.Counter(rt)).values())
    prec = ns / len(pt) if pt else 0.0
    rec = ns / len(rt) if rt else 0.0
    return dict(
        contains=float(bool(r) and r in p),
        f1=(2 * prec * rec / (prec + rec) if ns else 0.0),
        tok_recall=float(rec),
    )


def grounded(pred: str, ctx_norm: str) -> float:
    words = [t for t in norm_text(pred).split() if t not in ENGLISH_STOP_WORDS]
    ctx = set(ctx_norm.split())
    return float(np.mean([t in ctx for t in words])) if words else np.nan


def categorize_reader_error(row: pd.Series) -> str:
    if row["contains"] == 1 or row["f1"] >= 0.5:
        return "correct"
    if row["abstain"]:
        return "false abstain"
    return "retrieval miss -> wrong" if not row["retr_hit"] else "reader error (gold retrieved)"