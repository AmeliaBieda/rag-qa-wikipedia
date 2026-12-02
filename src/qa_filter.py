"""Question-set quality filter + small statistics helpers.

Shared by scripts/01b_filter_questions.py, 02_run_retrieval.py and 03_run_reader_and_xai.py so that
all steps evaluate on exactly the same question file.

Filters remove the main noise sources found in the error analysis:
  * math / flattened-LaTeX questions or answers (MediaWiki plain-text export destroys formulas),
  * referential / underspecified questions ("these two terms", "between a vector and a vector"),
  * trivial or broken answers (too short, too long, yes/no, answer leaked in the question),
  * duplicates, and (optionally) over-representation of a few flagship articles.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import PROC

QUESTIONS_VALIDATED = PROC / "questions_validated.csv"  # manual validation (final release)
QUESTIONS_CLEAN = PROC / "questions_clean.csv"          # output of 01b_filter_questions.py
QUESTIONS_RAW = PROC / "questions_split.csv"            # original generated split

_ANSWER_COLS = ("answer", "reference", "ref", "gold_answer", "answer_text")
_ARTICLE_COLS = ("article", "title", "article_title", "page_title", "source_title")

_MATH_CHARS = re.compile(r"[\u0370-\u03ff\u2190-\u22ff\u27c0-\u27ef\u2980-\u2aff=^|\\{}<>_~\u221a\u00d7\u00f7\u00b1]")
_FUNC_LIKE = re.compile(r"\b[A-Za-z]{1,3}\([^()\s]{1,15}\)")           # p(c), L(xxy), p(y|x)
_GLUED = re.compile(r"(?<![A-Za-z])[A-Z]{2}(?!s\b)[a-z]{1,3}\b")        # XRnp, YRnq (flattened R^{n x p})
_REFERENTIAL = re.compile(
    r"\b(these|those|this|the following|the above|the latter|the former|the two|aforementioned|mentioned)\b"
    r"|\bsuch\b(?! as\b)",
    re.I,
)
_SAME_BETWEEN = re.compile(r"\bbetween (?:an? |the )?(\w+) and (?:an? |the )?\1\b", re.I)
_PLAIN_PUNCT = set(".,;:'\"?!()-/%&$\u2019\u201c\u201d")


def _is_mathy(text: str) -> bool:
    t = str(text)
    if not t:
        return False
    if _MATH_CHARS.search(t) or _FUNC_LIKE.search(t) or _GLUED.search(t):
        return True
    odd = sum(1 for c in t if not (c.isalnum() or c.isspace() or c in _PLAIN_PUNCT))
    digits = sum(c.isdigit() for c in t)
    return odd / len(t) > 0.08 or (len(t) > 6 and digits / len(t) > 0.4)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _find(df: pd.DataFrame, candidates, required: bool = True):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"None of {candidates} found in question file columns: {list(df.columns)}. "
                       "Adjust _ANSWER_COLS/_ARTICLE_COLS in src/qa_filter.py.")
    return None


def filter_questions(df: pd.DataFrame, max_per_article: int | None = 8, seed: int = 42):
    """Return (clean_df, removed_df_with_reason). The dev/test split label is kept untouched."""
    acol = _find(df, _ANSWER_COLS)
    arcol = _find(df, _ARTICLE_COLS, required=False)
    q = df["question"].astype(str)
    a = df[acol].astype(str)
    reason = pd.Series("", index=df.index, dtype=object)

    def mark(mask: pd.Series, why: str) -> None:
        m = mask.fillna(False).astype(bool) & (reason == "")
        reason[m] = why

    mark(q.map(_is_mathy) | a.map(_is_mathy), "math / flattened formula")
    mark(q.map(lambda s: bool(_REFERENTIAL.search(s) or _SAME_BETWEEN.search(s))), "referential / underspecified")
    mark(q.str.split().str.len() < 5, "question too short")
    a_len, a_words = a.str.strip().str.len(), a.str.split().str.len()
    mark((a_len < 3) | (a_words > 25) | a.str.lower().str.strip().isin(["yes", "no", "true", "false"]),
         "answer too short/long/yes-no")
    mark(pd.Series([(len(_norm(x)) > 0 and _norm(x) in _norm(y)) for x, y in zip(a, q)], index=df.index),
         "answer leaked in question")
    mark(q.map(_norm).duplicated(keep="first"), "duplicate question")

    if arcol and max_per_article:
        kept = df[reason == ""].sample(frac=1, random_state=seed)
        over = kept.groupby(["split", arcol]).cumcount() >= max_per_article
        reason[over[over].index] = f"article cap ({max_per_article})"

    clean = df[reason == ""].sort_index().reset_index(drop=True)
    removed = df[reason != ""].assign(reason=reason[reason != ""])
    return clean, removed


def load_questions(verbose: bool = True) -> pd.DataFrame:
    """validated > clean > raw. Index is reset so every step sees the same row order."""
    path = next((p for p in (QUESTIONS_VALIDATED, QUESTIONS_CLEAN, QUESTIONS_RAW) if p.exists()), QUESTIONS_RAW)
    df = pd.read_csv(path).reset_index(drop=True)
    if verbose:
        print(f"[questions] using {path.name}: {df.split.value_counts().to_dict()}")
        if path == QUESTIONS_RAW:
            print("[questions] WARNING: unfiltered questions. Run `python -m scripts.01b_filter_questions` first.")
    return df


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42):
    """Mean and percentile bootstrap CI over queries -> (mean, lo, hi)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a, b, n_boot: int = 5000, alpha: float = 0.05, seed: int = 42):
    """Paired bootstrap of mean(a - b) -> (diff, lo, hi, share_of_resamples_with_diff<=0)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return (float("nan"),) * 4
    idx = np.random.default_rng(seed).integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)), float((means <= 0).mean()))
