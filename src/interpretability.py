"""Visualization, model interpretability (XAI), and failure analysis utilities.

Generates and saves diagnostic plots to `reports/figures/`: corpus EDA histograms, retrieval
recall@k comparisons, 2D t-SNE projections of dense chunk embeddings, lexical-overlap shortcut
checks, BM25 vs. dense complementarity counts, query-term occlusion attributions for dense
similarity, and tables of retrieval failures and reader error categories.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from src.config import FIG
from src.metrics import categorize_reader_error, evaluate_retrieval
from src.retrievers import tok


def plot_eda_lengths(eda: pd.DataFrame, show: bool = False) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    eda.words.hist(bins=25, ax=ax[0])
    ax[0].set_title("Words per article")
    eda.sections.hist(bins=20, ax=ax[1])
    ax[1].set_title("Sections per article")
    plt.tight_layout()
    plt.savefig(FIG / "eda_lengths.png", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_retrieval_recall(
    res_df: pd.DataFrame,
    ks: tuple[int, ...] = (1, 3, 5, 10),
    show: bool = False,
) -> None:
    main = res_df[~res_df.system.str.contains("chunk")].set_index("system")
    ax = main[[f"test_sec_R@{k}" for k in ks]].plot.bar(figsize=(11, 4))
    ax.set_ylabel("section recall@k (test)")
    plt.tight_layout()
    plt.savefig(FIG / "retrieval_recall.png", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(ax.figure)


def plot_tsne(
    dense_retriever,
    chunks: pd.DataFrame,
    label_name: str,
    seed: int = 42,
    top_n_articles: int = 10,
    show: bool = False,
) -> None:
    xy = TSNE(n_components=2, random_state=seed, init="pca", perplexity=30).fit_transform(
        dense_retriever.emb
    )
    top = chunks.article.value_counts().index[:top_n_articles]
    fig = plt.figure(figsize=(8, 6))
    plt.scatter(xy[:, 0], xy[:, 1], s=3, c="lightgray")
    for title in top:
        mask = (chunks.article == title).values
        plt.scatter(xy[mask, 0], xy[mask, 1], s=8, label=title)
    plt.legend(fontsize=7, markerscale=2)
    plt.title(f"t-SNE of chunk embeddings ({label_name})")
    plt.savefig(FIG / "tsne_chunks.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def shortcut_check(
    dfq: pd.DataFrame,
    chunks: pd.DataFrame,
    ranked_dict: dict,
    best_dense: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    tq = dfq[(dfq.split == "test") & (dfq.src_chunk_id >= 0)].copy()

    def ctoks(s: str) -> set[str]:
        return set(tok(s))

    tq["overlap"] = [
        len(ctoks(q) & ctoks(chunks.text.iloc[int(c)])) / max(1, len(ctoks(q)))
        for q, c in zip(tq.question, tq.src_chunk_id)
    ]
    tq["bucket"] = pd.qcut(
        tq.overlap.rank(method="first"), 3, labels=["low overlap", "mid", "high overlap"]
    )

    test_all = dfq[dfq.split == "test"]
    for nm in ("bm25", best_dense, "hybrid+rerank"):
        _, pq = evaluate_retrieval(ranked_dict[(nm, "test")], test_all, chunks)
        tq[f"{nm}_hit5"] = (pq.loc[tq.index, "sec_rank"] < 5).values

    summary = tq.groupby("bucket", observed=True)[
        [f"{n}_hit5" for n in ("bm25", best_dense, "hybrid+rerank")]
    ].mean()
    mean_overlap = tq.groupby("bucket", observed=True).overlap.mean().round(2).to_dict()
    return tq, summary, mean_overlap


def complementarity_summary(tq: pd.DataFrame, best_dense: str) -> dict[str, int]:
    b = tq["bm25_hit5"].values
    d = tq[f"{best_dense}_hit5"].values
    return {
        "both": int((b & d).sum()),
        "only BM25": int((b & ~d).sum()),
        f"only {best_dense}": int((~b & d).sum()),
        "neither": int((~b & ~d).sum()),
    }


def query_occlusion(question: str, chunk_text_idx: str, dense_retriever):
    words = question.split()
    variants = [question] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    qe = dense_retriever.encode_queries(variants)
    ce = dense_retriever.model.encode(
        [dense_retriever.cfg["d"] + chunk_text_idx],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    sims = (qe @ ce.T).ravel()
    return words, float(sims[0]), sims[0] - sims[1:]


def plot_query_occlusion(
    tq: pd.DataFrame,
    chunks: pd.DataFrame,
    dense_retriever,
    n_examples: int = 3,
    seed: int = 42,
    show: bool = False,
) -> None:
    ex = tq.sample(min(n_examples, len(tq)), random_state=seed)
    fig, axes = plt.subplots(len(ex), 1, figsize=(9, 3.2 * len(ex)))
    for ax, (_, r) in zip(np.atleast_1d(axes), ex.iterrows()):
        words, base, drop = query_occlusion(
            r.question, chunks.text_idx.iloc[int(r.src_chunk_id)], dense_retriever
        )
        ax.bar(range(len(words)), drop, color=np.where(drop > 0, "tab:green", "tab:red"))
        ax.set_xticks(range(len(words)))
        ax.set_xticklabels(words, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"sim(query, source chunk)={base:.2f} | {r.article}", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG / "query_occlusion.png", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def get_retrieval_failures(
    tq: pd.DataFrame,
    dfq: pd.DataFrame,
    chunks: pd.DataFrame,
    ranked_dense_test: np.ndarray,
    best_dense: str,
    limit: int = 8,
) -> pd.DataFrame:
    miss = tq[~tq[f"{best_dense}_hit5"]]
    pos = {qid: i for i, qid in enumerate(dfq[dfq.split == "test"].qid)}
    rows = []
    for _, r in miss.head(limit).iterrows():
        top1 = chunks.iloc[ranked_dense_test[pos[r.qid]][0]]
        rows.append(
            dict(
                question=r.question,
                gold=r.sec_id.split("::")[1],
                top1=f"{top1.article}::{top1.section}",
                bm25_hit5=bool(r["bm25_hit5"]),
            )
        )
    return pd.DataFrame(rows)


def reader_error_taxonomy(reader_outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    tax = {
        cond: pd.Series(
            [categorize_reader_error(r) for _, r in df[df.answerable].iterrows()]
        ).value_counts()
        for cond, df in reader_outputs.items()
        if cond != "no_retrieval"
    }
    return pd.DataFrame(tax).fillna(0).astype(int)