"""Cached resource loaders for Movies and Amazon All_Beauty domains."""

import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommenders.collaborative import CollaborativeFilteringModel
from src.recommenders.content_models import DomainContentEngine
from src.utils.config import load_config


@st.cache_resource
def get_config() -> Dict[str, Any]:
    return load_config()


@st.cache_data
def load_domain_data(domain: str, mtime: float = 0.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cfg = get_config()
    pdir = Path(cfg["resolved_paths"]["processed_dir"])
    if domain == "movies":
        return (
            pd.read_parquet(pdir / "tmdb_movies_clean.parquet"),
            pd.read_parquet(pdir / "movielens_ratings_clean.parquet"),
        )
    if domain == "electronics":
        return (
            pd.read_parquet(pdir / "electronics_items_clean.parquet"),
            pd.read_parquet(pdir / "electronics_reviews_clean.parquet"),
        )
    return (
        pd.read_parquet(pdir / "amazon_items_clean.parquet"),
        pd.read_parquet(pdir / "amazon_reviews_clean.parquet"),
    )


def get_domain_mtime(domain: str) -> float:
    cfg = get_config()
    pdir = Path(cfg["resolved_paths"]["processed_dir"])
    fname = "tmdb_movies_clean.parquet" if domain == "movies" else ("electronics_items_clean.parquet" if domain == "electronics" else "amazon_items_clean.parquet")
    p = pdir / fname
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_resource
def load_domain_models(domain: str, mtime: float = 0.0) -> Tuple[DomainContentEngine, CollaborativeFilteringModel]:
    cfg = get_config()
    mdir = Path(cfg["resolved_paths"]["models_dir"]) / domain
    items_df, _ = load_domain_data(domain, mtime=mtime)
    content = DomainContentEngine.load(mdir / "content", items_df)
    cf = CollaborativeFilteringModel.load(mdir / "cf")
    return content, cf


@st.cache_data
def load_benchmarks() -> Dict[str, Any]:
    rdir = PROJECT_ROOT / "experiments" / "results"
    out: Dict[str, Any] = {}
    if (rdir / "hybrid_benchmark_movies.csv").exists():
        out["movies"] = pd.read_csv(rdir / "hybrid_benchmark_movies.csv")
    if (rdir / "hybrid_benchmark_amazon.csv").exists():
        out["amazon"] = pd.read_csv(rdir / "hybrid_benchmark_amazon.csv")
    if (rdir / "clustering_summary.json").exists():
        with open(rdir / "clustering_summary.json", "r", encoding="utf-8") as f:
            out["clustering"] = json.load(f)
    return out
