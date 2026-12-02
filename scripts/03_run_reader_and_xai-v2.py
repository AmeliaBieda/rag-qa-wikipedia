"""Step 3: LLM reader evaluation (separate from retrieval), interpretability, and error analysis.

Run from the repository root: `python -m scripts.03_run_reader_and_xai [--n-answerable 100]`.

Changes vs. previous version:
  * questions come from `load_questions()` and are checked against the rankings saved by step 2
    (prevents silently mixing a new question file with old rankings),
  * bootstrap 95% CIs for reader metrics + paired bootstrap differences between conditions,
  * diagnostic of false abstentions (abstained although the answer string was in the context),
  * context-size ablation (k_reader) for hybrid+rerank,
  * --n-answerable to evaluate more than 60 questions (60 answerable gives very wide CIs).
"""
import argparse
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
from src.qa_filter import bootstrap_ci, load_questions, paired_bootstrap_diff
from src.reader import (
    LLMReader,
    evaluate_reader_condition,
    prepare_reader_questions,
    reader_vs_retriever_breakdown,
)
from src.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever


def reader_ci_table(preds: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for cond, g in preds.groupby("condition", sort=False):
        is_ans = g["answerable"].astype(bool)
        ans, un = g[is_ans], g[~is_ans]
        row = {"condition": cond, "n_answerable": len(ans), "n_unanswerable": len(un)}
        for m in ("contains", "f1", "abstain"):
            mean, lo, hi = bootstrap_ci(ans[m].astype(float).to_numpy(), seed=seed)
            row.update({m: mean, f"{m}_lo": lo, f"{m}_hi": hi})
        mean, lo, hi = bootstrap_ci(un["abstain"].astype(float).to_numpy(), seed=seed)
        row.update({"abstain_on_unanswerable": mean, "abstain_on_unanswerable_lo": lo,
                    "abstain_on_unanswerable_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def paired_diffs(preds: pd.DataFrame, pairs, seed: int) -> pd.DataFrame:
    ans = preds[preds["answerable"].astype(bool)]
    rows = []
    for m in ("contains", "f1"):
        wide = ans.pivot_table(index="question", columns="condition", values=m, aggfunc="first")
        for a, b in pairs:
            if a in wide and b in wide:
                sub = wide[[a, b]].dropna()
                d, lo, hi, p = paired_bootstrap_diff(sub[a], sub[b], seed=seed)
                rows.append({"metric": m, "A": a, "B": b, "n": len(sub), "diff_A_minus_B": d,
                             "ci_lo": lo, "ci_hi": hi, "p_diff<=0": p})
    return pd.DataFrame(rows).round(3)


def false_abstain_diagnostic(preds: pd.DataFrame) -> pd.DataFrame:
    ans = preds[preds["answerable"].astype(bool)]
    rows = []
    for cond, g in ans.groupby("condition", sort=False):
        ab = g["abstain"].astype(bool)
        in_ctx = pd.to_numeric(g["ans_in_ctx"], errors="coerce").fillna(0) > 0
        rows.append({
            "condition": cond,
            "n": len(g),
            "abstained": int(ab.sum()),
            "abstained_with_answer_in_ctx": int((ab & in_ctx).sum()),
            "share_of_answerable_in_ctx_that_abstained": round(float((ab & in_ctx).sum() / max(in_ctx.sum(), 1)), 3),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-answerable", type=int, default=None, help="override cfg['reader']['n_reader_questions']")
    ap.add_argument("--k-ablation", type=int, nargs="*", default=[3, 8], help="extra k_reader values for hybrid+rerank")
    ap.add_argument("--skip-xai", action="store_true")
    ap.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports-v2"),
        help="output directory for reports and figures (default: reports-v2)",
    )
    args = ap.parse_args()

    ensure_dirs()
    reports_dir = args.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    init_mlflow(cfg["mlflow_experiment"])

    chunks = pd.read_parquet(PROC / "chunks.parquet")
    dfq = load_questions()
    meta = json.loads((PROC / "retrieval_meta.json").read_text(encoding="utf-8"))
    best_dense = meta["best_dense"]
    best_dense_key = best_dense.replace("dense-", "")

    npz = np.load(PROC / "retrieval_ranked.npz")
    ranked_dict = {tuple(k.split("__")): npz[k] for k in npz.files}

    # Guard: rankings from step 2 must match the current question file row-for-row
    for split in ("dev", "test"):
        n_now, n_saved = int((dfq.split == split).sum()), len(ranked_dict[(best_dense, split)])
        if n_now != n_saved:
            raise RuntimeError(
                f"Question file has {n_now} {split} questions but saved rankings have {n_saved}. "
                "Re-run `python -m scripts.02_run_retrieval` after changing the questions."
            )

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

    # --- LLM Reader ---
    r_cfg = cfg["reader"]
    n_q = args.n_answerable or r_cfg["n_reader_questions"]
    reader = LLMReader(r_cfg["model"], device=device)
    reader_q = prepare_reader_questions(dfq, n_q, seed=seed)
    print("Reader model:", r_cfg["model"])
    print("Reader questions:", reader_q.answerable.value_counts().to_dict())

    conditions = {
        "no_retrieval": None,
        "bm25": bm25,
        best_dense: dense,
        "hybrid+rerank": hybrid_rerank,
    }

    def log_condition(cond, k, df_pred, summary):
        with mlflow.start_run(run_name=f"reader-{cond}"):
            mlflow.log_params(
                dict(reader=r_cfg["model"], retriever=cond, k=k,
                     n_answerable=int(df_pred.answerable.sum()),
                     n_unanswerable=int((~df_pred.answerable).sum()), seed=seed)
            )
            mlflow.log_metrics(
                {k_: float(v) for k_, v in summary.items() if k_ != "condition" and not pd.isna(v)}
            )

    reader_out, reader_sum, all_preds = {}, [], []
    for cond, ret in conditions.items():
        summary, df_pred = evaluate_reader_condition(
            cond, ret, reader, reader_q, chunks, k_reader=r_cfg["k_reader"]
        )
        reader_out[cond] = df_pred
        reader_sum.append(summary)
        all_preds.append(df_pred)
        log_condition(cond, r_cfg["k_reader"], df_pred, summary)

    reader_table = pd.DataFrame(reader_sum).round(3)
    reader_table.to_csv(REPORTS / "reader_results.csv", index=False)
    preds_all = pd.concat(all_preds, ignore_index=True)
    preds_all.to_json(REPORTS / "reader_predictions.jsonl", orient="records", lines=True, force_ascii=False)
    print("\n--- Reader results ---")
    print(reader_table.to_string(index=False))

    breakdown = reader_vs_retriever_breakdown(reader_out).round(3)
    breakdown.to_csv(REPORTS / "reader_vs_retriever.csv", index=False)
    print("\n--- Reader vs Retriever ---")
    print(breakdown.to_string(index=False))

    # --- Uncertainty + diagnostics (new) ---
    ci = reader_ci_table(preds_all, seed)
    ci.to_csv(REPORTS / "reader_results_ci.csv", index=False)
    print("\n--- Reader results with 95% bootstrap CIs ---")
    print(ci.to_string(index=False))

    pairs = [("hybrid+rerank", "bm25"), ("hybrid+rerank", best_dense), (best_dense, "bm25"),
             ("hybrid+rerank", "no_retrieval")]
    diffs = paired_diffs(preds_all, pairs, seed)
    diffs.to_csv(REPORTS / "reader_paired_diffs.csv", index=False)
    print("\n--- Paired bootstrap differences (if CI contains 0, the difference is noise) ---")
    print(diffs.to_string(index=False))

    fa = false_abstain_diagnostic(preds_all)
    fa.to_csv(REPORTS / "false_abstain_diagnostic.csv", index=False)
    print("\n--- False abstentions despite answer in context ---")
    print(fa.to_string(index=False))

    # --- Context-size ablation for hybrid+rerank (new) ---
    abl_rows, abl_preds = [], []
    for k in args.k_ablation:
        if k == r_cfg["k_reader"] or k > cfg["retrieval"]["rerank_top_n"]:
            continue
        cond = f"hybrid+rerank@k{k}"
        summary, df_pred = evaluate_reader_condition(cond, hybrid_rerank, reader, reader_q, chunks, k_reader=k)
        abl_rows.append(summary)
        abl_preds.append(df_pred)
        log_condition(cond, k, df_pred, summary)
    if abl_rows:
        abl = pd.DataFrame(abl_rows).round(3)
        abl.to_csv(REPORTS / "reader_k_ablation.csv", index=False)
        pd.concat(abl_preds, ignore_index=True).to_json(
            REPORTS / "reader_predictions_k_ablation.jsonl", orient="records", lines=True, force_ascii=False
        )
        print("\n--- Reader k ablation (hybrid+rerank) ---")
        print(abl.to_string(index=False))

    taxonomy = reader_error_taxonomy(reader_out)
    taxonomy.to_csv(REPORTS / "reader_error_taxonomy.csv")
    print("\n--- Reader error taxonomy ---")
    print(taxonomy)

    if args.skip_xai:
        return

    # --- Interpretability and error analysis ---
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


if __name__ == "__main__":
    main()
