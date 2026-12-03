"""Preprocessing module for TMDB 5000, MovieLens Latest Small, and Amazon All_Beauty."""

import ast
import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _safe_literal_eval(val: Any) -> List[Dict[str, Any]]:
    if pd.isna(val) or not isinstance(val, str):
        return []
    try:
        out = ast.literal_eval(val)
        return out if isinstance(out, list) else []
    except (ValueError, SyntaxError):
        return []


def _collapse_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _clean_prose(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def preprocess_tmdb_and_movielens(config: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean TMDB 5000 and link with MovieLens Latest Small ratings via tmdbId."""
    paths = config["resolved_paths"]
    tmdb_dir = Path(paths["tmdb_dir"])
    ml_dir = Path(paths["movielens_dir"]) / config["datasets"]["movielens"]["extracted_subdir"]

    movies_raw = pd.read_csv(tmdb_dir / config["datasets"]["tmdb"]["movies_file"])
    credits_raw = pd.read_csv(tmdb_dir / config["datasets"]["tmdb"]["credits_file"])
    merged = movies_raw.merge(
        credits_raw[["movie_id", "cast", "crew"]].drop_duplicates("movie_id"),
        left_on="id",
        right_on="movie_id",
        how="inner",
    )

    merged = merged.sort_values("vote_count", ascending=False)
    merged = merged.drop_duplicates("movie_id").drop_duplicates("title")
    merged["overview"] = merged["overview"].fillna("").astype(str).str.strip()
    merged = merged[merged["overview"].str.len() >= 10].copy()
    merged["release_date"] = merged["release_date"].fillna("Unknown").astype(str)
    merged["release_year"] = merged["release_date"].str.slice(0, 4)
    merged["vote_average"] = pd.to_numeric(merged["vote_average"], errors="coerce").fillna(0.0).clip(0.0, 10.0)
    merged["vote_count"] = pd.to_numeric(merged["vote_count"], errors="coerce").fillna(0).astype(int)

    merged["genres_list"] = merged["genres"].apply(lambda x: [i["name"].strip() for i in _safe_literal_eval(x) if i.get("name")])
    merged["keywords_list"] = merged["keywords"].apply(lambda x: [i["name"].strip() for i in _safe_literal_eval(x) if i.get("name")][:10])
    merged["cast_list"] = merged["cast"].apply(lambda x: [i["name"].strip() for i in _safe_literal_eval(x) if i.get("name")][:5])
    merged["director"] = merged["crew"].apply(
        lambda x: next((i["name"].strip() for i in _safe_literal_eval(x) if i.get("job") == "Director" and i.get("name")), "")
    )

    merged["genres_str"] = merged["genres_list"].apply(", ".join)
    merged["keywords_str"] = merged["keywords_list"].apply(", ".join)
    merged["cast_str"] = merged["cast_list"].apply(", ".join)
    merged["primary_genre"] = merged["genres_list"].apply(lambda l: l[0] if l else "Unknown")

    merged["bow_text"] = merged.apply(
        lambda r: (
            " ".join(
                [_collapse_token(g) for g in r["genres_list"]] * 2
                + [_collapse_token(k) for k in r["keywords_list"]]
                + [_collapse_token(c) for c in r["cast_list"]]
                + ([_collapse_token(r["director"])] * 2 if r["director"] else [])
            )
            + " "
            + _clean_prose(r["overview"])
        ).strip(),
        axis=1,
    )
    merged["semantic_text"] = merged.apply(
        lambda r: (
            f"Title: {r['title']}. Genres: {r['genres_str'] or 'Unknown'}. "
            f"Overview: {r['overview']} Keywords: {r['keywords_str']}. "
            f"Cast: {r['cast_str']}. Director: {r['director']}."
        ),
        axis=1,
    )

    keep_cols = [
        "movie_id", "title", "genres_list", "genres_str", "primary_genre",
        "overview", "keywords_list", "keywords_str", "cast_list", "cast_str",
        "director", "vote_average", "vote_count", "release_date", "release_year",
        "bow_text", "semantic_text",
    ]
    tmdb_clean = merged[keep_cols].sort_values("movie_id").reset_index(drop=True)

    # Link MovieLens ratings to TMDB movie_id via links.csv
    links_df = pd.read_csv(ml_dir / "links.csv").dropna(subset=["tmdbId"])
    links_df["tmdbId"] = links_df["tmdbId"].astype(int)
    valid_tmdb_ids = set(tmdb_clean["movie_id"].astype(int))
    links_df = links_df[links_df["tmdbId"].isin(valid_tmdb_ids)].drop_duplicates("movieId")
    ml_to_tmdb = dict(zip(links_df["movieId"].astype(int), links_df["tmdbId"]))

    ratings_df = pd.read_csv(ml_dir / "ratings.csv")
    ratings_df["movie_id"] = ratings_df["movieId"].map(ml_to_tmdb)
    ratings_clean = ratings_df.dropna(subset=["movie_id"]).copy()
    ratings_clean["movie_id"] = ratings_clean["movie_id"].astype(int)
    ratings_clean["user_id"] = ratings_clean["userId"].astype(int)
    ratings_clean = ratings_clean[["user_id", "movie_id", "rating", "timestamp"]].sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    logger.info(
        "TMDB clean: %d movies | MovieLens linked ratings: %d rows across %d users and %d movies",
        len(tmdb_clean),
        len(ratings_clean),
        ratings_clean["user_id"].nunique(),
        ratings_clean["movie_id"].nunique(),
    )
    return tmdb_clean, ratings_clean


def preprocess_amazon_all_beauty(
    config: Dict[str, Any],
    min_item_reviews: int = 5,
    min_user_reviews: int = 3,
    max_items: int = 5000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean Amazon Reviews 2023 (All_Beauty) metadata and user-item interactions."""
    paths = config["resolved_paths"]
    amz_dir = Path(paths["amazon_dir"])
    amz_cfg = config["datasets"]["amazon_all_beauty"]

    reviews_path = amz_dir / amz_cfg["reviews_file"]
    meta_path = amz_dir / amz_cfg["meta_file"]

    # 1. Stream reviews and keep core interaction columns
    rev_rows = []
    with gzip.open(reviews_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            uid = obj.get("user_id")
            asin = obj.get("parent_asin") or obj.get("asin")
            rating = obj.get("rating")
            if uid and asin and rating is not None:
                rev_rows.append((uid, asin, float(rating), int(obj.get("timestamp", 0))))

    rev_df = pd.DataFrame(rev_rows, columns=["user_id", "item_id", "rating", "timestamp"])
    rev_df = rev_df.drop_duplicates(subset=["user_id", "item_id"], keep="last")

    # Filter active items and users for dense collaborative signal
    item_counts = rev_df["item_id"].value_counts()
    active_items = item_counts[item_counts >= min_item_reviews].index
    rev_df = rev_df[rev_df["item_id"].isin(active_items)]

    user_counts = rev_df["user_id"].value_counts()
    active_users = user_counts[user_counts >= min_user_reviews].index
    rev_df = rev_df[rev_df["user_id"].isin(active_users)].copy()

    # Keep top max_items by review count for fast CPU embedding & evaluation
    top_items = rev_df["item_id"].value_counts().head(max_items).index
    rev_df = rev_df[rev_df["item_id"].isin(top_items)].reset_index(drop=True)
    target_asins = set(rev_df["item_id"].unique())

    # 2. Stream metadata ONLY for active target_asins
    meta_rows = []
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            asin = obj.get("parent_asin")
            if asin not in target_asins:
                continue
            title = str(obj.get("title") or "").strip()
            if not title:
                continue
            features = obj.get("features") or []
            desc = obj.get("description") or []
            details = obj.get("details") or {}
            store = str(obj.get("store") or details.get("Brand") or "Unknown").strip()
            categories = obj.get("categories") or []
            images = obj.get("images") or []
            image_url = ""
            if images and isinstance(images[0], dict):
                image_url = images[0].get("large") or images[0].get("thumb") or ""

            full_desc = " ".join(
                [str(x) for x in features if x] + [str(x) for x in desc if x]
            ).strip()
            cats_str = ", ".join([str(c) for c in categories if c]) or "All Beauty"

            bow_text = (
                f"{_collapse_token(store)} {_clean_prose(title)} {_clean_prose(cats_str)} {_clean_prose(full_desc)}"
            ).strip()
            semantic_text = (
                f"Product: {title}. Brand: {store}. Category: {cats_str}. "
                f"Description: {full_desc[:500] or title}"
            )

            meta_rows.append({
                "item_id": asin,
                "title": title,
                "brand": store,
                "categories_str": cats_str,
                "average_rating": float(obj.get("average_rating") or 0.0),
                "rating_number": int(obj.get("rating_number") or 0),
                "price": str(obj.get("price") or "N/A"),
                "description": full_desc[:600],
                "image_url": image_url,
                "bow_text": bow_text,
                "semantic_text": semantic_text,
            })

    items_clean = pd.DataFrame(meta_rows).drop_duplicates("item_id").reset_index(drop=True)
    valid_items = set(items_clean["item_id"])
    rev_clean = rev_df[rev_df["item_id"].isin(valid_items)].sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    logger.info(
        "Amazon All_Beauty clean: %d products | %d interactions across %d users",
        len(items_clean),
        len(rev_clean),
        rev_clean["user_id"].nunique(),
    )
    return items_clean, rev_clean


def save_all_processed(
    tmdb_clean: pd.DataFrame,
    ml_ratings: pd.DataFrame,
    amz_items: pd.DataFrame,
    amz_reviews: pd.DataFrame,
    config: Dict[str, Any],
) -> None:
    out_dir = Path(config["resolved_paths"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tmdb_clean.to_parquet(out_dir / "tmdb_movies_clean.parquet", index=False)
    ml_ratings.to_parquet(out_dir / "movielens_ratings_clean.parquet", index=False)
    amz_items.to_parquet(out_dir / "amazon_items_clean.parquet", index=False)
    amz_reviews.to_parquet(out_dir / "amazon_reviews_clean.parquet", index=False)
    logger.info("Saved all 4 processed parquet files to %s", out_dir)
