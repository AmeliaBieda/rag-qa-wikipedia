"""Step 2: Retrieval benchmark, chunk-size ablation, FAISS index export, and MLflow logging.

Run from the repository root: `python -m scripts.02_run_retrieval`.
Evaluates TF-IDF, BM25, dense bi-encoders (flat & HNSW), hybrid RRF, cross-encoder reranking,
rerank-depth and chunk-size ablations on `dev` and `test`.

Changes vs. previous version:
  * questions come from `load_questions()` (validated > filtered > raw), so all steps share one file,
  * bootstrap 95% CIs over queries for every per-query metric returned by `evaluate_retrieval`,
  * per-query results saved to reports/retrieval_per_query.csv (for paired tests in the notebook),
  * rerank-depth ablation (top_n), and a note that nDCG is not comparable across chunk sizes.
"""

import json
import time

import mlflow
import numpy as np
import pandas as pd

from src.chunking import build_chunks
from src.config import PROC, REPORTS, ensure_dirs, get_device, init_mlflow, load_config, set_seed
from src.data import load_or_download_articles
from src.interpretability import plot_retrieval_recall
from src.metrics import evaluate_retrieval
from src.qa_filter import bootstrap_ci, load_questions
from src.retrievers import (
    BM25Retriever,
    DENSE_MODELS,
    DenseRetriever,
    HybridRetriever,
    RerankRetriever,
    TfidfRetriever,
)


def _per_query_frame(per_q, n: int):
    """Best-effort conversion of the 2nd return value of evaluate_retrieval to a per-query DataFrame."""
    if isinstance(per_q, pd.DataFrame):
        df = per_q.copy()
    elif isinstance(per_q, dict):
        try:
            df = pd.DataFrame(per_q)
        except Exception:
            return None
    else:
        return None
    return df.reset_index(drop=True) if len(df) == n else None


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    init_mlflow(cfg["mlflow_experiment"])

    articles = load_or_download_articles()
    chunks = pd.read_parquet(PROC / "chunks.parquet")
    dfq = load_questions()

    kmax = cfg["retrieval"]["k_max"]
    ks = tuple(cfg["retrieval"]["ks"])
    chunk_words = cfg["chunking"]["chunk_words"]

    results, ranked_store, systems, per_query_frames = [], {}, {}, []

    def run_retrieval(name: str, retriever, ch_df: pd.DataFrame, params: dict, build: bool = True):
        t0 = time.perf_counter()
        if build:
            retriever.build(ch_df)
        build_s = time.perf_counter() - t0

        row = {"system": name, **params, "build_s": round(build_s, 1)}
        for split in ("dev", "test"):
            q = dfq[dfq.split == split]
            t0 = time.perf_counter()
            ranked = retriever.search(q.question.tolist(), kmax)
            row[f"{split}_ms_per_query"] = (time.perf_counter() - t0) / len(q) * 1000
            metrics, per_q = evaluate_retrieval(ranked, q, ch_df, ks=ks, kmax=kmax)
            row.update({f"{split}_{k}": v for k, v in metrics.items()})
            ranked_store[f"{name}__{split}"] = ranked

            pq = _per_query_frame(per_q, len(q))
            if pq is not None:
                for col in pq.select_dtypes(include=[np.number, bool]).columns:
                    _, lo, hi = bootstrap_ci(pq[col].to_numpy(dtype=float), seed=seed)
                    row[f"{split}_{col}_ci_lo"], row[f"{split}_{col}_ci_hi"] = lo, hi
                per_query_frames.append(pq.assign(system=name, split=split, question=q.question.values))

        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {"chunk_words": chunk_words, "n_chunks": len(ch_df), "seed": seed}
                | {k: str(v) for k, v in params.items()}
            )
            mlflow.log_metrics(
                {
                    k.replace("@", "_at_"): float(v)
                    for k, v in row.items()
                    if isinstance(v, (int, float, np.floating)) and "_ci_" not in k
                }
            )

        results.append(row)
        print(
            f"{name:28s} dev R@5={row['dev_sec_R@5']:.3f} | "
            f"test R@5={row['test_sec_R@5']:.3f}  MRR={row['test_mrr@10']:.3f}  "
            f"{row['test_ms_per_query']:.1f} ms/q"
        )
        return row

    def reg(name: str, retriever, **params):
        systems[name] = retriever
        return run_retrieval(name, retriever, chunks, params)

    # 1. Classical baselines
    reg("tfidf", TfidfRetriever(), approach="lexical", features="tfidf 1-2gram")
    reg("bm25", BM25Retriever(), approach="lexical", k1=1.5, b=0.75)

    # 2. Dense bi-encoders + exact FAISS
    for key in DENSE_MODELS:
        reg(
            f"dense-{key}",
            DenseRetriever(key, device=device, index_type="flat"),
            approach="dense",
            model=DENSE_MODELS[key]["name"],
            index="flat",
        )

    # 3. Approximate HNSW index
    reg(
        "dense-bge-small-hnsw",
        DenseRetriever("bge-small", device=device, index_type="hnsw"),
        approach="dense",
        model=DENSE_MODELS["bge-small"]["name"],
        index="hnsw M=32 ef=64",
    )

    # 4. Best dense on dev -> Hybrid RRF -> Cross-encoder reranker
    best_dense = max(
        (n for n in systems if n.startswith("dense-") and "hnsw" not in n),
        key=lambda n: [r for r in results if r["system"] == n][0]["dev_sec_R@5"],
    )
    print("best dense on dev:", best_dense)
    idx_path = systems[best_dense].save_index()
    print("saved FAISS index:", idx_path)

    systems["hybrid"] = HybridRetriever(systems["bm25"], systems[best_dense])
    run_retrieval(
        f"hybrid-bm25+{best_dense}",
        systems["hybrid"],
        chunks,
        dict(approach="hybrid", fusion="RRF k=60", dense=best_dense),
    )

    rr_model = cfg["retrieval"]["reranker_model"]
    rr_top_n = cfg["retrieval"]["rerank_top_n"]
    systems["hybrid+rerank"] = RerankRetriever(
        systems["hybrid"], device=device, model_name=rr_model, top_n=rr_top_n
    )
    run_retrieval(
        "hybrid+rerank",
        systems["hybrid+rerank"],
        chunks,
        dict(approach="hybrid+cross-encoder", reranker=rr_model, top_n=rr_top_n),
    )

    # 4b. Rerank-depth ablation (how many hybrid candidates does the cross-encoder see?)
    for n in cfg["retrieval"].get("rerank_ablation_top_n", [10, 50]):
        if n == rr_top_n or n < kmax:
            continue
        run_retrieval(
            f"hybrid+rerank-top{n}",
            RerankRetriever(systems["hybrid"], device=device, model_name=rr_model, top_n=n),
            chunks,
            dict(approach="ablation-rerank-depth", reranker=rr_model, top_n=n),
        )

    # 5. Chunk-size ablation
    # NOTE: nDCG@10 is NOT comparable across chunk sizes (the number of relevant chunks per gold
    # section changes with chunk size). Compare sections via Recall@k / MRR@10 instead.
    for size in cfg["chunking"]["ablation_sizes"]:
        ch = build_chunks(
            articles,
            size=size,
            overlap=cfg["chunking"]["overlap"],
            min_words=cfg["chunking"]["min_chunk_words"],
        )
        for nm, ret in (
            ("bm25", BM25Retriever()),
            ("dense-bge-small", DenseRetriever("bge-small", device=device)),
        ):
            run_retrieval(
                f"{nm}-chunk{size}",
                ret,
                ch,
                dict(approach="ablation-chunk", chunk_words=size, n_chunks=len(ch)),
            )

    # Save results, per-query metrics, rankings for the next step
    res_df = pd.DataFrame(results)
    res_df.to_csv(REPORTS / "retrieval_results.csv", index=False)
    if per_query_frames:
        pd.concat(per_query_frames, ignore_index=True).to_csv(REPORTS / "retrieval_per_query.csv", index=False)
    else:
        print("NOTE: evaluate_retrieval did not return a per-query table; CIs and per-query CSV skipped.")
    np.savez_compressed(PROC / "retrieval_ranked.npz", **ranked_store)
    (PROC / "retrieval_meta.json").write_text(
        json.dumps(
            {
                "best_dense": best_dense,
                "n_dev": int((dfq.split == "dev").sum()),
                "n_test": int((dfq.split == "test").sum()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_retrieval_recall(res_df, ks=ks, show=False)


if __name__ == "__main__":
    main()
