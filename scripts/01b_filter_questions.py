"""Step 1b: filter noisy generated questions (math, referential, broken answers, duplicates).

Run from the repository root: `python -m scripts.01b_filter_questions`.
Reads data/processed/questions_split.csv, writes data/processed/questions_clean.csv and
reports/question_filter_removed.csv. Steps 02 and 03 pick up questions_clean.csv automatically
(or questions_validated.csv if you create one by manual validation).
"""
import argparse

from src.config import PROC, REPORTS, ensure_dirs, load_config
from src.qa_filter import QUESTIONS_CLEAN, QUESTIONS_RAW, filter_questions

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-article", type=int, default=8, help="0 disables the per-article cap")
    args = ap.parse_args()

    ensure_dirs()
    seed = load_config()["seed"]
    df = pd.read_csv(QUESTIONS_RAW)
    clean, removed = filter_questions(df, max_per_article=args.max_per_article or None, seed=seed)

    clean.to_csv(QUESTIONS_CLEAN, index=False)
    removed.to_csv(REPORTS / "question_filter_removed.csv", index=False)

    print(f"before: {df.split.value_counts().to_dict()}")
    print(f"after : {clean.split.value_counts().to_dict()}")
    print("\nremoved by reason:")
    print(removed.reason.value_counts().to_string())
    print("\nSample of removed questions (check by eye!):")
    print(removed[["question", "reason"]].sample(min(15, len(removed)), random_state=seed).to_string(index=False))
    if (clean.split == "test").sum() < 80:
        print("\nWARNING: fewer than 80 test questions left; consider --max-per-article 0 or generating more questions.")
    print(f"\nsaved: {QUESTIONS_CLEAN}")


if __name__ == "__main__":
    main()
