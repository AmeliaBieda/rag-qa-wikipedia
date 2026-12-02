"""Text normalization and sliding-window document chunking.

Splits parsed Wikipedia article sections into fixed-size overlapping word windows (configured via
`configs/base.yaml`), prepends `Article - Section` headers for indexing (`text_idx`), and provides
`norm_text()` for consistent lowercase/punctuation normalization during evaluation.
"""

import re

import numpy as np
import pandas as pd

from src.data import split_sections


def norm_text(s: str) -> str:
    s = re.sub(r"\[\d+\]", " ", s.lower())
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def build_chunks(
    articles: list[dict],
    size: int,
    overlap: float,
    min_words: int,
) -> pd.DataFrame:
    rows = []
    stride = max(1, int(size * (1 - overlap)))
    for a in articles:
        for si, (sec, text) in enumerate(split_sections(a["text"])):
            words = text.split()
            if len(words) < min_words:
                continue
            for s in range(0, len(words), stride):
                w = words[s:s + size]
                if len(w) < min_words and s > 0:
                    break
                rows.append(
                    dict(
                        article=a["title"],
                        sec_id=f"{a['title']}::{si}:{sec}",
                        section=sec,
                        text=" ".join(w),
                    )
                )
                if s + size >= len(words):
                    break

    df = pd.DataFrame(rows)
    df["chunk_id"] = np.arange(len(df))
    df["text_idx"] = (
        np.where(
            df.section == "Introduction",
            df.article + "\n",
            df.article + " - " + df.section + "\n",
        )
        + df.text
    )
    df["norm"] = df.text.map(norm_text)
    df["n_words"] = df.text.str.split().str.len()
    return df