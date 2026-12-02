# Retrieval-Augmented Question Answering over Wikipedia ML Articles

End-to-end Retrieval-Augmented Generation (RAG) question-answering system over a self-contained corpus of English Wikipedia Machine Learning articles. The project compares classical lexical baselines against neural bi-encoders (FAISS), hybrid Reciprocal Rank Fusion (RRF), and cross-encoder reranking, evaluating retrieval quality and LLM reader answer quality separately.

**Course:** Analysis of Unstructured Data (Wrocław University of Science and Technology)  
**Team:** Karolina Bakalarz, Amelia Bieda, Aleksandra Szczur, Agnieszka Staszkiewicz

---

## Pipeline Overview

```text
Wikipedia ML articles (300)
  -> Section parsing & sliding-window chunking (4,581 base chunks)
  -> Retrieval (TF-IDF / BM25 / Dense FAISS flat & HNSW / Hybrid RRF / Cross-Encoder)
  -> LLM Reader (Qwen2.5-Instruct, with and without retrieval)
  -> Separate Evaluation (Recall@k, MRR@10, nDCG@10 | Contains, Token F1, Abstention, Groundedness)
  -> Interpretability & Error Analysis (t-SNE, lexical shortcut check, query-term occlusion)
```

---

## Repository Structure

```text
rag-qa-wikipedia/
├── configs/
│   ├── base.yaml                 # Hyperparameters, model names, seeds, and ablation settings
│   └── corpus_manifest.json      # Wikipedia titles, page IDs, revision IDs, and timestamps
├── data/
│   ├── raw/                      # wikipedia_ml.jsonl (excluded from Git; see Release data-v1)
│   ├── interim/                  # questions_generated.csv (excluded from Git; see Release data-v1)
│   └── processed/                # chunks.parquet, emb_*.npy (excluded); questions_split.csv (in Git)
├── models/                       # Saved FAISS indices (excluded from Git)
├── mlruns/                       # Local MLflow experiment tracking logs
├── notebooks/                    # Exploratory, modeling, interpretability, and final report notebooks
├── reports/
│   ├── figures/                  # Generated EDA, retrieval, t-SNE, and occlusion figures
│   └── presentation.pdf          # Final presentation slides (PDF)
├── scripts/
│   ├── 01_prepare_data.py        # Ingestion, EDA, chunking, QA generation, and dev/test split
│   ├── 02_run_retrieval.py       # Retrieval benchmarks, chunk-size ablation, FAISS export
│   └── 03_run_reader_and_xai.py  # LLM reader evaluation, interpretability, and error taxonomy
├── src/
│   ├── config.py                 # Config loader, paths, seeds, device detection, MLflow init
│   ├── data.py                   # MediaWiki API fetcher, section parser, EDA stats
│   ├── chunking.py               # Text normalization and sliding-window chunker
│   ├── questions.py              # Flan-T5 QA generator, manual validation loader, group split
│   ├── retrievers.py             # TF-IDF, BM25, FAISS Dense (flat/HNSW), Hybrid RRF, Reranker
│   ├── reader.py                 # Qwen2.5 reader wrapper, prompts, reader evaluation
│   ├── metrics.py                # Retrieval metrics, QA metrics, groundedness, error taxonomy
│   └── interpretability.py       # t-SNE, shortcut check, complementarity, query occlusion plots
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset & How to Obtain It

- **Source:** 300 English Wikipedia articles collected from `Category:Machine learning` (~4.0M characters, 4,581 base chunks of up to 200 words with 15% overlap and a 30-word minimum).
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (**CC BY-SA 4.0**).
- **Reproducibility:** Raw text, intermediate datasets, embeddings, and FAISS indices are excluded from Git. Exact article revisions are recorded in `configs/corpus_manifest.json`.

### Option 1: Use Precomputed GitHub Releases (Recommended)

Download the frozen releases to ensure every run uses the exact same corpus revisions, chunks, and splits while skipping slow CPU steps (Wikipedia scraping, Flan-T5 QA generation, and chunk embedding).

#### 1. Corpus & QA Snapshot — Release [`data-v1`](https://github.com/AmeliaBieda/rag-qa-wikipedia/releases/tag/data-v1)
1. Download **`data_snapshot_v1.zip`** from **Assets**.
2. Extract the archive and place each file into its target path inside the repository root:

| Extracted File | Target Path | Description |
|---|---|---|
| `wikipedia_ml.jsonl` | `data/raw/wikipedia_ml.jsonl` | 300 English Wikipedia ML articles (plain text + revision metadata) |
| `questions_generated.csv` | `data/interim/questions_generated.csv` | Candidate QA pairs generated with `google/flan-t5-base` for manual review |
| `chunks.parquet` | `data/processed/chunks.parquet` | 4,581 base chunks (200 words, 15% overlap) |
| `questions_split.csv` | `data/processed/questions_split.csv` | Article-grouped `dev`/`test` split (123 dev / 117 test; also tracked in Git) |

With `data-v1` in place, skip Step 1 (`01_prepare_data.py`) and start from `02_run_retrieval.py`.

#### 2. Precomputed Embeddings & FAISS Index — Release [`artifacts-v1`](https://github.com/AmeliaBieda/rag-qa-wikipedia/releases/tag/artifacts-v1) *(Optional)*
1. Download **`artifacts_v1.zip`** from **Assets**.
2. Extract it **directly into the repository root** (`rag-qa-wikipedia/`) — folder paths are already preserved inside the archive:
   - `models/faiss_*.faiss` — pre-built FAISS index of the best dense retriever (for instant querying and live demo)
   - `data/processed/emb_*.npy` — cached chunk embeddings for all dense models and chunk-size ablations
   - `data/processed/retrieval_ranked.npz` & `data/processed/retrieval_meta.json` — saved rankings and metadata reused by Step 3

With both `data-v1` and `artifacts-v1` extracted, you can skip Steps 1–2 and run `03_run_reader_and_xai.py` directly.

---

### Option 2: Rebuild Everything from Scratch

If you prefer not to download any releases, run the pipeline sequentially from the repository root:

```bash
python -m scripts.01_prepare_data
python -m scripts.02_run_retrieval
python -m scripts.03_run_reader_and_xai
```

This fetches 300 Wikipedia articles via the MediaWiki API, builds chunks, generates QA pairs and splits, computes all dense embeddings and FAISS indices, and runs the reader/XAI evaluation (a GPU is strongly recommended for Steps 1–3).

---

## Environment Setup

Requires **Python 3.11 or 3.12** (64-bit).

```bash
git clone https://github.com/AmeliaBieda/rag-qa-wikipedia.git
cd rag-qa-wikipedia

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

> **Hardware note:** All models and hyperparameters are configured in `configs/base.yaml`. On CPU-only machines, use `google/flan-t5-base` for question generation and `Qwen/Qwen2.5-0.5B-Instruct` for the LLM reader. On GPU (e.g., Google Colab / Kaggle), `google/flan-t5-large` and `Qwen/Qwen2.5-1.5B-Instruct` can be used.

---

## Running the Pipeline

Run all pipeline scripts as modules from the repository root:

```bash
# 1. Data ingestion, EDA, chunking, QA generation & splitting (SKIP if using Release data-v1)
python -m scripts.01_prepare_data

# 2. Retrieval benchmarks, chunk-size ablations (100/200/400), FAISS index export, MLflow logging
python -m scripts.02_run_retrieval

# 3. LLM reader evaluation (answerable + out-of-corpus) and XAI / error analysis outputs
python -m scripts.03_run_reader_and_xai
```

*(On Windows PowerShell without an activated environment, replace `python` with `.\.venv\Scripts\python.exe`.)*

### Experiment Tracking (MLflow)

All experiments are logged under the `rag-wikipedia-ml` experiment using `SEED = 42` and a leakage-free `GroupShuffleSplit` by article title:

```bash
mlflow ui
```

Open `http://127.0.0.1:5000` in your browser to inspect parameters, metrics, and runs.

---

## Evaluation & Interpretability

- **Retrieval (evaluated independently):** Section-level, article-level, and answer-string `Recall@k` (`k = 1, 3, 5, 10`), `MRR@10`, `nDCG@10`, index build time, and per-query latency across TF-IDF, BM25, MiniLM, BGE-small, BGE-base, HNSW vs. Flat FAISS, Hybrid RRF, and Cross-Encoder reranking.
- **Reader (evaluated independently):** `Contains`, token-level `F1`, token recall, false abstention rate, abstention rate on 12 out-of-corpus unanswerable queries, and lexical groundedness across `no_retrieval`, `bm25`, best dense, and `hybrid+rerank`.
- **Interpretability & Error Analysis:** 2D t-SNE projections of dense chunk embeddings, lexical-overlap shortcut check, BM25 vs. dense complementarity, query-term occlusion attributions, retrieval miss inspection, and reader error taxonomy.

---

## Roadmap & Stretch Goals

- [x] **Milestone 1:** Team formation, topic selection, corpus specification, and initial roadmap.
- [x] **Milestone 2:** Modular `src/` + `scripts/` codebase, 300-article Wikipedia ML snapshot (`data-v1`), lexical baselines, FAISS dense/hybrid/reranked retrievers, chunk-size ablation, Qwen2.5 reader, MLflow tracking, and initial XAI.
- [ ] **Final Release (Week 15):**
  - Manual validation of generated questions (`data/processed/questions_validated.csv`) plus hand-written paraphrased and multi-article questions.
  - Hallucination / faithfulness detection (NLI verifier and LLM-as-a-judge validated against human annotations).
  - Reader ablation over `k` and context ordering.
  - Live demo loading pre-built FAISS indices without rebuilding on the fly.
