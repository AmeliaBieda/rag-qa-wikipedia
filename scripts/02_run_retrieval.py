"""Step 2: Retrieval benchmark, chunk-size ablation, FAISS index export, and MLflow logging.

Run from the repository root: `python -m scripts.02_run_retrieval`.
Evaluates TF-IDF, BM25, dense bi-encoders (flat & HNSW), hybrid RRF, cross-encoder reranking, and
chunk-size ablations (100/200/400 words) on `dev` and `test`. Logs all runs to MLflow, saves the
best dense FAISS index to `models/`, and exports results and charts to `reports/`.
"""

import json
import time

import mlflow
import numpy as np
import pandas as pd

from src.config import PROC, REPORTS, ensure_dirs, get_device, init_mlflow, load_config, set_seed
from src.chunking import build_chunks
from src.data import load_or_download_articles
from src.interpretability import plot_retrieval_recall
from src.metrics import evaluate_retrieval
from src.retrievers import (
    BM25Retriever,
    DENSE_MODELS,
    DenseRetriever,
    HybridRetriever,
    RerankRetriever,
    TfidfRetriever,
)


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    init_mlflow(cfg["mlflow_experiment"])

    articles = load_or_download_articles()
    chunks = pd.read_parquet(PROC / "chunks.parquet")
    dfq = pd.read_csv(PROC / "questions_split.csv")

    kmax = cfg["retrieval"]["k_max"]
    ks = tuple(cfg["retrieval"]["ks"])
    chunk_words = cfg["chunking"]["chunk_words"]

    results, ranked_store, systems = [], {}, {}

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
            metrics, _ = evaluate_retrieval(ranked, q, ch_df, ks=ks, kmax=kmax)
            row.update({f"{split}_{k}": v for k, v in metrics.items()})
            ranked_store[f"{name}__{split}"] = ranked

        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {"chunk_words": chunk_words, "n_chunks": len(ch_df), "seed": seed}
                | {k: str(v) for k, v in params.items()}
            )
            mlflow.log_metrics(
                {
                    k.replace("@", "_at_"): float(v)
                    for k, v in row.items()
                    if isinstance(v, (int, float, np.floating))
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

    # 1. Baseline'y klasyczne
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

    # 3. Indeks przybliżony HNSW
    reg(
        "dense-bge-small-hnsw",
        DenseRetriever("bge-small", device=device, index_type="hnsw"),
        approach="dense",
        model=DENSE_MODELS["bge-small"]["name"],
        index="hnsw M=32 ef=64",
    )

    # 4. Najlepszy dense na dev -> Hybrid RRF -> Cross-encoder reranker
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

    systems["hybrid+rerank"] = RerankRetriever(
        systems["hybrid"],
        device=device,
        model_name=cfg["retrieval"]["reranker_model"],
        top_n=cfg["retrieval"]["rerank_top_n"],
    )
    run_retrieval(
        "hybrid+rerank",
        systems["hybrid+rerank"],
        chunks,
        dict(
            approach="hybrid+cross-encoder",
            reranker=cfg["retrieval"]["reranker_model"],
            top_n=cfg["retrieval"]["rerank_top_n"],
        ),
    )

    # 5. Ablacja rozmiaru chunka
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

    # Zapis wyników, wykresu i rankingów dla kolejnego kroku
    res_df = pd.DataFrame(results)
    res_df.to_csv(REPORTS / "retrieval_results.csv", index=False)
    np.savez_compressed(PROC / "retrieval_ranked.npz", **ranked_store)
    (PROC / "retrieval_meta.json").write_text(
        json.dumps({"best_dense": best_dense}, indent=2), encoding="utf-8"
    )
    plot_retrieval_recall(res_df, ks=ks, show=False)


if __name__ == "__main__":
    main()