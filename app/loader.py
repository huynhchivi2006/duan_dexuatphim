"""Cached resource loaders for the Streamlit application."""

import json
from pathlib import Path
import sys
from typing import Any, Dict
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommenders import (
    CountRecommender,
    EmbeddingRecommender,
    KMeansRecommender,
    SvdRecommender,
    TfidfRecommender,
)
from src.utils.config import load_config


@st.cache_resource
def get_config() -> Dict[str, Any]:
    return load_config()


@st.cache_data
def get_movies_df() -> pd.DataFrame:
    cfg = get_config()
    parquet_path = Path(cfg["resolved_paths"]["processed_movies"])
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {parquet_path}. Please run 'python train.py' first."
        )
    return pd.read_parquet(parquet_path)


@st.cache_resource
def get_recommenders() -> Dict[str, Any]:
    cfg = get_config()
    movies_df = get_movies_df()
    models_root = Path(cfg["resolved_paths"]["models_dir"])

    return {
        "CountVectorizer + Cosine": CountRecommender.load(models_root / "countvectorizer", movies_df),
        "TF-IDF + Cosine": TfidfRecommender.load(models_root / "tfidf", movies_df),
        "TF-IDF + TruncatedSVD": SvdRecommender.load(models_root / "svd", movies_df),
        "Sentence Embeddings (all-MiniLM-L6-v2)": EmbeddingRecommender.load(models_root / "embeddings", movies_df),
        "Embeddings + K-Means": KMeansRecommender.load(models_root / "kmeans", movies_df),
    }


@st.cache_data
def get_experiment_results() -> Dict[str, Any]:
    cfg = get_config()
    res_dir = Path(cfg["resolved_paths"]["experiments_results"])
    data: Dict[str, Any] = {}

    comp_path = res_dir / "algorithm_comparison.csv"
    if comp_path.exists():
        data["comparison"] = pd.read_csv(comp_path)

    svd_path = res_dir / "svd_experiment.csv"
    if svd_path.exists():
        data["svd"] = pd.read_csv(svd_path)

    km_path = res_dir / "kmeans_experiment.csv"
    if km_path.exists():
        data["kmeans"] = pd.read_csv(km_path)

    cm_path = res_dir / "clustering_metrics.json"
    if cm_path.exists():
        with open(cm_path, "r", encoding="utf-8") as f:
            data["clustering_metrics"] = json.load(f)

    return data
