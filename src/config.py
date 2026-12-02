"""Project configuration, directory paths, reproducibility seeds, device selection, and MLflow setup.

Sets thread/runtime environment variables before importing Torch/FAISS to prevent OpenMP crashes,
loads hyperparameters from `configs/base.yaml`, ensures all project directories exist, and exposes
helper functions (`set_seed`, `get_device`, `init_mlflow`) shared across the entire pipeline.
"""

import os
import sys
# Ustawienia przed importem torch / faiss (stabilność na macOS/Windows)
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

if sys.platform == "darwin":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

import random
from pathlib import Path

import faiss
import mlflow
import numpy as np
import torch
import yaml

faiss.omp_set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
CFG = ROOT / "configs"


def ensure_dirs() -> None:
    for path in (RAW, INTERIM, PROC, MODELS, REPORTS, FIG, CFG):
        path.mkdir(parents=True, exist_ok=True)


def load_config(path: Path | str | None = None) -> dict:
    cfg_path = Path(path) if path else CFG / "base.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def init_mlflow(experiment_name: str) -> None:
    mlflow.set_tracking_uri((ROOT / "mlruns").resolve().as_uri())
    mlflow.set_experiment(experiment_name)