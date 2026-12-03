"""Clean TMDB 5000 metadata and build dual text representations (BoW + Semantic)."""

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _safe_literal_eval(value: Any) -> List[Dict[str, Any]]:
    """Safely parse JSON-like list strings from TMDB CSV columns."""
    if pd.isna(value) or not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def extract_names(value: Any, limit: int | None = None) -> List[str]:
    """Extract 'name' fields from a TMDB JSON list column."""
    items = _safe_literal_eval(value)
    names = [str(item["name"]).strip() for item in items if isinstance(item, dict) and item.get("name")]
    return names[:limit] if limit is not None else names


def extract_director(crew_value: Any) -> str:
    """Extract the primary director name from the TMDB crew JSON column."""
    items = _safe_literal_eval(crew_value)
    for item in items:
        if isinstance(item, dict) and item.get("job") == "Director" and item.get("name"):
            return str(item["name"]).strip()
    return ""


def _collapse_token(name: str) -> str:
    """Collapse spaces and lowercase multi-word names for BoW/TF-IDF matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _clean_prose(text: str) -> str:
    """Normalize overview prose for Bag-of-Words / TF-IDF."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess_movies(raw_df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Clean raw merged TMDB data and produce unified metadata fields."""
    top_cast_n = config["data"]["top_cast_n"]
    top_keywords_n = config["data"]["top_keywords_n"]
    min_overview_len = config["data"]["min_overview_length"]

    df = raw_df.copy()

    # Deduplicate by movie_id first, then by title (keeping higher vote_count)
    df = df.sort_values(by="vote_count", ascending=False)
    df = df.drop_duplicates(subset=["movie_id"], keep="first")
    df = df.drop_duplicates(subset=["title"], keep="first")

    # Handle missing values
    df["overview"] = df["overview"].fillna("").astype(str).str.strip()
    df = df[df["overview"].str.len() >= min_overview_len].copy()
    df["release_date"] = df["release_date"].fillna("Unknown").astype(str)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).clip(0.0, 10.0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)

    # Extract structured metadata lists
    df["genres_list"] = df["genres"].apply(lambda x: extract_names(x))
    df["keywords_list"] = df["keywords"].apply(lambda x: extract_names(x, limit=top_keywords_n))
    df["cast_list"] = df["cast"].apply(lambda x: extract_names(x, limit=top_cast_n))
    df["director"] = df["crew"].apply(extract_director)

    # Human-readable string versions for UI display & semantic text
    df["genres_str"] = df["genres_list"].apply(lambda lst: ", ".join(lst))
    df["keywords_str"] = df["keywords_list"].apply(lambda lst: ", ".join(lst))
    df["cast_str"] = df["cast_list"].apply(lambda lst: ", ".join(lst))
    df["primary_genre"] = df["genres_list"].apply(lambda lst: lst[0] if lst else "Unknown")
    df["release_year"] = df["release_date"].str.slice(0, 4)

    # Representation 1: Bag-of-Words / TF-IDF metadata soup
    # Repeating genres & director slightly boosts signal for lexical models
    def build_bow_text(row: pd.Series) -> str:
        genres_tok = [_collapse_token(g) for g in row["genres_list"]]
        kw_tok = [_collapse_token(k) for k in row["keywords_list"]]
        cast_tok = [_collapse_token(c) for c in row["cast_list"]]
        dir_tok = [_collapse_token(row["director"])] if row["director"] else []
        overview_clean = _clean_prose(row["overview"])
        tokens = genres_tok * 2 + kw_tok + cast_tok + dir_tok * 2
        return (" ".join(tokens) + " " + overview_clean).strip()

    # Representation 2: Natural semantic text for Sentence Transformers
    def build_semantic_text(row: pd.Series) -> str:
        parts = [
            f"Title: {row['title']}.",
            f"Genres: {row['genres_str'] or 'Unknown'}.",
            f"Overview: {row['overview']}",
        ]
        if row["keywords_str"]:
            parts.append(f"Keywords: {row['keywords_str']}.")
        if row["cast_str"]:
            parts.append(f"Cast: {row['cast_str']}.")
        if row["director"]:
            parts.append(f"Director: {row['director']}.")
        return " ".join(parts)

    df["bow_text"] = df.apply(build_bow_text, axis=1)
    df["semantic_text"] = df.apply(build_semantic_text, axis=1)

    keep_cols = [
        "movie_id",
        "title",
        "genres_list",
        "genres_str",
        "primary_genre",
        "overview",
        "keywords_list",
        "keywords_str",
        "cast_list",
        "cast_str",
        "director",
        "vote_average",
        "vote_count",
        "release_date",
        "release_year",
        "bow_text",
        "semantic_text",
    ]
    clean_df = df[keep_cols].sort_values("movie_id").reset_index(drop=True)
    logger.info("Preprocessed dataset: %d clean movies ready", len(clean_df))
    return clean_df


def create_benchmark_queries(clean_df: pd.DataFrame, config: Dict[str, Any]) -> List[int]:
    """Select a reproducible stratified sample of movie_ids for algorithm benchmarking."""
    n_queries = min(config["evaluation"]["num_benchmark_queries"], len(clean_df))
    seed = config["project"]["random_state"]
    rng = np.random.default_rng(seed)

    # Stratified sampling by primary_genre (only genres with >= 2 movies)
    genre_counts = clean_df["primary_genre"].value_counts()
    valid_genres = genre_counts[genre_counts >= 2].index
    eligible = clean_df[clean_df["primary_genre"].isin(valid_genres)]

    sampled_indices = []
    for genre, group in eligible.groupby("primary_genre"):
        prop = len(group) / len(eligible)
        take = max(1, int(round(prop * n_queries)))
        take = min(take, len(group))
        chosen = rng.choice(group.index.to_numpy(), size=take, replace=False)
        sampled_indices.extend(chosen.tolist())

    # Trim or pad to exact n_queries deterministically
    sampled_indices = sorted(set(sampled_indices))
    if len(sampled_indices) > n_queries:
        sampled_indices = sorted(rng.choice(sampled_indices, size=n_queries, replace=False).tolist())
    elif len(sampled_indices) < n_queries:
        remaining = list(set(clean_df.index.tolist()) - set(sampled_indices))
        extra = rng.choice(remaining, size=n_queries - len(sampled_indices), replace=False).tolist()
        sampled_indices = sorted(sampled_indices + extra)

    query_movie_ids = clean_df.loc[sampled_indices, "movie_id"].astype(int).tolist()
    return query_movie_ids


def save_processed_data(clean_df: pd.DataFrame, query_ids: List[int], config: Dict[str, Any]) -> None:
    """Persist processed dataset (Parquet + CSV) and benchmark query IDs."""
    paths = config["resolved_paths"]
    parquet_path = Path(paths["processed_movies"])
    csv_path = Path(paths["processed_movies_csv"])
    queries_path = Path(paths["benchmark_queries"])

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(parquet_path, index=False)
    clean_df.to_csv(csv_path, index=False)

    with open(queries_path, "w", encoding="utf-8") as f:
        json.dump({"query_movie_ids": query_ids, "count": len(query_ids)}, f, indent=2)

    logger.info("Saved processed data to %s and %s", parquet_path, queries_path)
