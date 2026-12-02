"""Step 1: Data ingestion, EDA plotting, chunking, question generation, and fixed dev/test splitting.

Run from the repository root: `python -m scripts.01_prepare_data`.
Downloads or loads the 300-article Wikipedia ML snapshot, saves `reports/figures/eda_lengths.png`
and `data/processed/chunks.parquet`, generates or loads validated QA pairs, and writes the frozen
article-grouped split to `data/processed/questions_split.csv`.
"""

from src.config import PROC, ensure_dirs, get_device, load_config, set_seed
from src.chunking import build_chunks
from src.data import build_eda_df, load_or_download_articles
from src.interpretability import plot_eda_lengths
from src.questions import create_splits, load_or_generate_questions


def main() -> None:
    ensure_dirs()
    cfg = load_config()
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    print("device:", device)

    # 1. Pobranie / załadowanie korpusu
    articles = load_or_download_articles()
    print(len(articles), "articles,", sum(len(a["text"]) for a in articles) // 1000, "k characters")

    # 2. EDA
    eda = build_eda_df(articles)
    print(eda.describe().round(1))
    print("duplicate titles:", eda.title.duplicated().sum())
    plot_eda_lengths(eda, show=False)

    # 3. Chunking bazowy
    ch_cfg = cfg["chunking"]
    chunks = build_chunks(
        articles,
        size=ch_cfg["chunk_words"],
        overlap=ch_cfg["overlap"],
        min_words=ch_cfg["min_chunk_words"],
    )
    chunks.to_parquet(PROC / "chunks.parquet", index=False)
    print(
        len(chunks),
        "chunks; words/chunk:",
        chunks.n_words.describe()[["mean", "min", "max"]].round(0).to_dict(),
    )

    # 4. Pytania + split dev/test
    q_cfg = cfg["questions"]
    dfq, used_val = load_or_generate_questions(
        chunks=chunks,
        qgen_model=q_cfg["qgen_model"],
        n_questions=q_cfg["n_questions"],
        max_q_per_article=q_cfg["max_q_per_article"],
        seed=seed,
        device=device,
    )
    print(len(dfq), "questions; validated file used:", used_val)

    dfq = create_splits(dfq, test_size=q_cfg["test_size"], seed=seed)
    print(
        dfq.split.value_counts().to_dict(),
        "| articles per split:",
        dfq.groupby("split").article.nunique().to_dict(),
    )


if __name__ == "__main__":
    main()