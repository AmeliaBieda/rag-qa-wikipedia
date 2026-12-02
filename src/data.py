"""Wikipedia corpus ingestion, section parsing, and exploratory data analysis (EDA) utilities.

Collects up to 300 English Wikipedia articles from `Category:Machine learning` (seeded with core ML
topics and expanded via BFS over subcategories) using the MediaWiki API with automatic retries.
Saves a reproducible local snapshot (`data/raw/wikipedia_ml.jsonl`) and revision manifest
(`configs/corpus_manifest.json`), splits articles by section while dropping reference sections,
and computes corpus length statistics.
"""

import collections
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

from src.config import CFG, RAW

SEED_TITLES_RAW = """Machine learning|Supervised learning|Unsupervised learning|Semi-supervised learning|Reinforcement learning|Deep learning|
Artificial neural network|Backpropagation|Convolutional neural network|Recurrent neural network|Long short-term memory|Gated recurrent unit|
Transformer (deep learning architecture)|Attention (machine learning)|Autoencoder|Generative adversarial network|Variational autoencoder|
Diffusion model|Support vector machine|Random forest|Decision tree learning|Gradient boosting|AdaBoost|Naive Bayes classifier|
K-nearest neighbors algorithm|K-means clustering|Hierarchical clustering|DBSCAN|Principal component analysis|
T-distributed stochastic neighbor embedding|Linear regression|Logistic regression|Regularization (mathematics)|Overfitting|
Cross-validation (statistics)|Bias-variance tradeoff|Gradient descent|Stochastic gradient descent|Hyperparameter optimization|
Feature engineering|Feature selection|Dimensionality reduction|Activation function|Rectifier (neural networks)|Batch normalization|
Word embedding|Word2vec|Large language model|Generative pre-trained transformer|BERT (language model)|Transfer learning|
Federated learning|Active learning (machine learning)|Anomaly detection|Association rule learning|Bayesian network|Hidden Markov model|
Gaussian process|Q-learning|Markov decision process|Multilayer perceptron|Perceptron|Self-supervised learning|Self-organizing map|
Boltzmann machine|Ensemble learning|Bootstrap aggregating|Confusion matrix|Receiver operating characteristic|Precision and recall|
Curse of dimensionality|Kernel method|Neural architecture search|Explainable artificial intelligence|Retrieval-augmented generation|
Reinforcement learning from human feedback|Learning rate|Loss function|Mixture of experts|Knowledge distillation"""

SEED_TITLES = list(dict.fromkeys(t.strip() for t in SEED_TITLES_RAW.replace("\n", "").split("|")))

WIKI_API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "PWr-AUD-RAG-student-project/0.1 (https://pwr.edu.pl; educational-use@pwr.edu.pl)"}

HEAD = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.M)
SKIP_SECTIONS = {
    "see also", "references", "external links", "further reading",
    "notes", "sources", "bibliography", "footnotes", "citations",
}
SKIP_TITLE_PREFIXES = (
    "List of ", "Outline of ", "Index of ", "Glossary of ",
    "Timeline of ", "Comparison of ", "History of ",
)
SKIP_SUBCAT_KEYWORDS = (
    "researchers", "people", "companies", "conferences", "journals",
    "books", "competitions", "organizations", "stubs", "templates",
)


def _build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(UA)
    retry_strategy = Retry(
        total=6,
        backoff_factor=2.0,
        status_forcelist=[429, 500, 502, 503, 504],
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry_strategy))
    return session


def collect_category_titles(
    session: requests.Session,
    root_category: str = "Category:Machine learning",
    max_depth: int = 2,
    max_candidates: int = 700,
    filter_subcats: bool = True,
) -> list[str]:
    """Zbiera tytuły artykułów z kategorii Wikipedii i jej podkategorii (BFS)."""
    queue = collections.deque([(root_category, 0)])
    visited_cats = {root_category}
    titles: list[str] = []
    seen_titles: set[str] = set()

    while queue and len(titles) < max_candidates:
        cat, depth = queue.popleft()
        cmcontinue = None

        while len(titles) < max_candidates:
            params = dict(
                action="query",
                format="json",
                formatversion=2,
                list="categorymembers",
                cmtitle=cat,
                cmtype="page|subcat",
                cmlimit=500,
            )
            if cmcontinue:
                params["cmcontinue"] = cmcontinue

            r = session.get(WIKI_API, params=params, timeout=60)
            r.raise_for_status()
            data = r.json()

            for item in data.get("query", {}).get("categorymembers", []):
                title = item["title"]
                ns = item["ns"]
                if ns == 0:  # zwykły artykuł
                    if title not in seen_titles and not title.startswith(SKIP_TITLE_PREFIXES):
                        seen_titles.add(title)
                        titles.append(title)
                elif ns == 14 and depth < max_depth and title not in visited_cats:
                    low = title.lower()
                    if not filter_subcats or not any(kw in low for kw in SKIP_SUBCAT_KEYWORDS):
                        visited_cats.add(title)
                        queue.append((title, depth + 1))

            cmcontinue = data.get("continue", {}).get("cmcontinue")
            if not cmcontinue:
                break
            time.sleep(0.2)

        time.sleep(0.2)

    return titles


def fetch_article(title: str, session: requests.Session) -> dict | None:
    params = dict(
        action="query",
        format="json",
        formatversion=2,
        prop="extracts|revisions",
        explaintext=1,
        exsectionformat="wiki",
        rvprop="ids|timestamp",
        redirects=1,
        titles=title,
    )
    r = session.get(WIKI_API, params=params, timeout=60)
    r.raise_for_status()
    p = r.json()["query"]["pages"][0]
    if p.get("missing") or not p.get("extract"):
        return None
    rev = p["revisions"][0]
    return dict(
        title=p["title"],
        pageid=p["pageid"],
        revid=rev["revid"],
        timestamp=rev["timestamp"],
        text=p["extract"],
    )


def _save_snapshot_and_manifest(articles: list[dict], snap: Path) -> None:
    with snap.open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    manifest = [
        {k: a[k] for k in ("title", "pageid", "revid", "timestamp")} | {"n_chars": len(a["text"])}
        for a in articles
    ]
    (CFG / "corpus_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def load_or_download_articles(
    target_n: int = 300,
    min_words: int = 200,
    snap_path: Path | None = None,
) -> list[dict]:
    snap = snap_path or (RAW / "wikipedia_ml.jsonl")
    cached = [json.loads(line) for line in snap.open(encoding="utf-8")] if snap.exists() else []
    by_pageid = {a["pageid"]: a for a in cached}

    if len(by_pageid) >= target_n:
        return list(by_pageid.values())[:target_n]

    session = _build_session()
    print(f"Cached articles: {len(by_pageid)}/{target_n}. Collecting titles from Category:Machine learning...")
    cat_titles = collect_category_titles(session, max_depth=2, max_candidates=target_n * 3, filter_subcats=True)
    if len(cat_titles) < target_n:
        cat_titles += collect_category_titles(session, max_depth=2, max_candidates=target_n * 3, filter_subcats=False)

    candidates = list(dict.fromkeys(SEED_TITLES + cat_titles))
    seen_titles = {a["title"] for a in by_pageid.values()}

    pbar = tqdm(total=target_n, initial=len(by_pageid), desc="downloading articles")
    new_count = 0
    for title in candidates:
        if len(by_pageid) >= target_n:
            break
        if title in seen_titles:
            continue

        article = fetch_article(title, session)
        time.sleep(0.5)  # ~2 req/s, bezpiecznie poniżej limitów Wikimedia
        if not article:
            continue
        if article["pageid"] in by_pageid:
            continue
        if len(article["text"].split()) < min_words:
            continue

        by_pageid[article["pageid"]] = article
        seen_titles.add(article["title"])
        new_count += 1
        pbar.update(1)

        # Okresowy zapis, żeby nie stracić postępu w razie przerwania połączenia
        if new_count % 25 == 0:
            _save_snapshot_and_manifest(list(by_pageid.values()), snap)

    pbar.close()
    articles = list(by_pageid.values())[:target_n]
    _save_snapshot_and_manifest(articles, snap)
    return articles


def split_sections(text: str) -> list[tuple[str, str]]:
    out, last, name = [], 0, "Introduction"
    for m in HEAD.finditer(text):
        out.append((name, text[last:m.start()]))
        name, last = m.group(2), m.end()
    out.append((name, text[last:]))
    return [
        (n, re.sub(r"\s+", " ", t).strip())
        for n, t in out
        if n.lower() not in SKIP_SECTIONS and t.strip()
    ]


def build_eda_df(articles: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "title": a["title"],
            "words": len(a["text"].split()),
            "sections": len(split_sections(a["text"])),
        }
        for a in articles
    ])