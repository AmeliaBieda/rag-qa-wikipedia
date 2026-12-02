"""Step 3: LLM reader evaluation (separate from retrieval), interpretability, and error analysis.

Run from the repository root: `python -m scripts.03_run_reader_and_xai`.
Reuses cached embeddings and saved rankings to evaluate the Qwen reader across four conditions
(no retrieval, BM25, best dense, hybrid+rerank) on answerable and out-of-corpus queries, logs
metrics to MLflow, and produces t-SNE, shortcut check, query-occlusion plots, and error tables.
"""
import json

import mlflow
import numpy as np
import pandas as pd

from src.config import PROC, REPORTS, ensure_dirs, get_device, init_mlflow, load_config, set_seed
from src.interpretability import (
    complementarity_summary,
    get_retrieval_failures,
    plot_query_occlusion,
    plot_tsne,
    reader_error_taxonomy,
    shortcut_check,
)
from src.reader import (
    LLMReader,
    evaluate_reader_condition,
    prepare_reader_questions,
    reader_vs_retriever_breakdown,
)
from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    init_mlflow(cfg["mlflow_experiment"])

    chunks = pd.read_parquet(PROC / "chunks.parquet")
    dfq = pd.read_csv(PROC / "questions_split.csv")
    meta = json.loads((PROC / "retrieval_meta.json").read_text(encoding="utf-8"))
    best_dense = meta["best_dense"]
    best_dense_key = best_dense.replace("dense-", "")

    # Odtworzenie rankingów z poprzedniego etapu
    npz = np.load(PROC / "retrieval_ranked.npz")
    ranked_dict = {tuple(k.split("__")): npz[k] for k in npz.files}

    # Szybkie załadowanie retrieverów (embeddingi wczytują się z cache .npy)
    bm25 = BM25Retriever()
    bm25.build(chunks)
    dense = DenseRetriever(best_dense_key, device=device, index_type="flat")
    dense.build(chunks)
    hybrid = HybridRetriever(bm25, dense)
    hybrid_rerank = RerankRetriever(
        hybrid,
        device=device,
        model_name=cfg["retrieval"]["reranker_model"],
        top_n=cfg["retrieval"]["rerank_top_n"],
    )
    hybrid_rerank.build(chunks)

    # --- Sekcja 5: LLM Reader ---
    r_cfg = cfg["reader"]
    reader = LLMReader(r_cfg["model"], device=device)
    reader_q = prepare_reader_questions(dfq, r_cfg["n_reader_questions"], seed=seed)
    print("Reader questions:", reader_q.answerable.value_counts().to_dict())

    conditions = {
        "no_retrieval": None,
        "bm25": bm25,
        best_dense: dense,
        "hybrid+rerank": hybrid_rerank,
    }

    reader_out, reader_sum, all_preds = {}, [], []
    for cond, ret in conditions.items():
        summary, df_pred = evaluate_reader_condition(
            cond, ret, reader, reader_q, chunks, k_reader=r_cfg["k_reader"]
        )
        reader_out[cond] = df_pred
        reader_sum.append(summary)
        all_preds.append(df_pred)

        with mlflow.start_run(run_name=f"reader-{cond}"):
            mlflow.log_params(
                dict(
                    reader=r_cfg["model"],
                    retriever=cond,
                    k=r_cfg["k_reader"],
                    n_answerable=int(df_pred.answerable.sum()),
                    n_unanswerable=int((~df_pred.answerable).sum()),
                    seed=seed,
                )
            )
            mlflow.log_metrics(
                {k: float(v) for k, v in summary.items() if k != "condition" and not pd.isna(v)}
            )

    reader_table = pd.DataFrame(reader_sum).round(3)
    reader_table.to_csv(REPORTS / "reader_results.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_json(
        REPORTS / "reader_predictions.jsonl", orient="records", lines=True, force_ascii=False
    )
    print("\n--- Reader results ---")
    print(reader_table.to_string(index=False))

    breakdown = reader_vs_retriever_breakdown(reader_out).round(3)
    breakdown.to_csv(REPORTS / "reader_vs_retriever.csv", index=False)
    print("\n--- Reader vs Retriever ---")
    print(breakdown.to_string(index=False))

    # --- Sekcja 6: Interpretowalność i analiza błędów ---
    plot_tsne(dense, chunks, label_name=best_dense, seed=seed, show=False)

    tq, overlap_summary, mean_overlap = shortcut_check(dfq, chunks, ranked_dict, best_dense)
    print("\n--- Shortcut check ---")
    print(overlap_summary.round(3))
    print("mean overlap per bucket:", mean_overlap)

    comp = complementarity_summary(tq, best_dense)
    print("\n--- Complementarity at k=5 ---")
    print(comp)

    plot_query_occlusion(tq, chunks, dense, n_examples=3, seed=seed, show=False)

    failures = get_retrieval_failures(tq, dfq, chunks, ranked_dict[(best_dense, "test")], best_dense)
    failures.to_csv(REPORTS / "retrieval_failures.csv", index=False)
    print(f"\nMissed by {best_dense} at k=5: {int((~tq[f'{best_dense}_hit5']).sum())} / {len(tq)}")

    taxonomy = reader_error_taxonomy(reader_out)
    taxonomy.to_csv(REPORTS / "reader_error_taxonomy.csv")
    print("\n--- Reader error taxonomy ---")
    print(taxonomy)


if __name__ == "__main__":
    main()