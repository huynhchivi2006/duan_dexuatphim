"""Download and validate TMDB 5000, MovieLens Latest Small, and Amazon Reviews 2023 (All_Beauty only)."""

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List
import zipfile
import pandas as pd
import requests
from tqdm import tqdm

from src.utils.logger import get_logger

logger = get_logger(__name__)


def download_file_stream(
    url: str,
    dest: Path,
    fallback_url: str | None = None,
    timeout: int = 120,
) -> Path:
    """Stream-download a file atomically using a temporary .part file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("File already exists, skipping download: %s (%.2f MB)", dest.name, dest.stat().st_size / (1024 * 1024))
        return dest

    urls_to_try = [u for u in (url, fallback_url) if u]
    last_error: Exception | None = None

    for attempt_url in urls_to_try:
        temp_path = dest.with_suffix(dest.suffix + ".part")
        try:
            logger.info("Downloading %s -> %s", attempt_url, dest)
            with requests.get(attempt_url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                total_bytes = int(resp.headers.get("Content-Length", 0))
                with open(temp_path, "wb") as f, tqdm(
                    total=total_bytes if total_bytes > 0 else None,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            if temp_path.stat().st_size == 0:
                raise ValueError(f"Downloaded file is empty: {attempt_url}")
            temp_path.replace(dest)
            logger.info("Saved %s (%.2f MB)", dest.name, dest.stat().st_size / (1024 * 1024))
            return dest
        except Exception as exc:
            last_error = exc
            logger.warning("Download failed from %s: %s", attempt_url, exc)
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download {dest.name}: {last_error}")


def download_and_validate_tmdb(config: Dict[str, Any]) -> Dict[str, Any]:
    """Download and validate TMDB 5000 movies & credits CSVs."""
    tmdb_cfg = config["datasets"]["tmdb"]
    tmdb_dir = Path(config["resolved_paths"]["tmdb_dir"])

    movies_path = download_file_stream(
        tmdb_cfg["movies_url"],
        tmdb_dir / tmdb_cfg["movies_file"],
        fallback_url=tmdb_cfg.get("movies_fallback_url"),
    )
    credits_path = download_file_stream(
        tmdb_cfg["credits_url"],
        tmdb_dir / tmdb_cfg["credits_file"],
        fallback_url=tmdb_cfg.get("credits_fallback_url"),
    )

    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path)

    req_movies = {"id", "title", "genres", "overview", "keywords", "vote_average", "vote_count", "release_date"}
    req_credits = {"movie_id", "title", "cast", "crew"}

    missing_m = req_movies - set(movies_df.columns)
    missing_c = req_credits - set(credits_df.columns)
    if missing_m:
        raise ValueError(f"TMDB movies CSV missing columns: {sorted(missing_m)}")
    if missing_c:
        raise ValueError(f"TMDB credits CSV missing columns: {sorted(missing_c)}")
    if movies_df.empty or credits_df.empty:
        raise ValueError("TMDB dataset is empty.")

    summary = {
        "dataset": "TMDB 5000",
        "movies_rows": int(len(movies_df)),
        "credits_rows": int(len(credits_df)),
        "status": "VALID",
    }
    logger.info("Validated TMDB 5000: %d movies, %d credits", len(movies_df), len(credits_df))
    return summary


def download_and_validate_movielens(config: Dict[str, Any]) -> Dict[str, Any]:
    """Download, extract, and validate MovieLens Latest Small."""
    ml_cfg = config["datasets"]["movielens"]
    ml_dir = Path(config["resolved_paths"]["movielens_dir"])
    zip_path = download_file_stream(ml_cfg["zip_url"], ml_dir / ml_cfg["zip_file"])

    extracted_dir = ml_dir / ml_cfg["extracted_subdir"]
    expected_files: List[str] = ml_cfg["expected_files"]

    if not all((extracted_dir / fname).exists() for fname in expected_files):
        logger.info("Extracting %s -> %s", zip_path.name, ml_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ml_dir)

    for fname in expected_files:
        fpath = extracted_dir / fname
        if not fpath.exists() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty MovieLens file: {fpath}")

    movies_df = pd.read_csv(extracted_dir / "movies.csv")
    ratings_df = pd.read_csv(extracted_dir / "ratings.csv")
    links_df = pd.read_csv(extracted_dir / "links.csv")

    if not {"movieId", "title", "genres"}.issubset(movies_df.columns):
        raise ValueError("MovieLens movies.csv missing required columns.")
    if not {"userId", "movieId", "rating", "timestamp"}.issubset(ratings_df.columns):
        raise ValueError("MovieLens ratings.csv missing required columns.")
    if not {"movieId", "imdbId", "tmdbId"}.issubset(links_df.columns):
        raise ValueError("MovieLens links.csv missing required columns.")

    summary = {
        "dataset": "MovieLens Latest Small",
        "movies_rows": int(len(movies_df)),
        "ratings_rows": int(len(ratings_df)),
        "unique_users": int(ratings_df["userId"].nunique()),
        "links_rows": int(len(links_df)),
        "status": "VALID",
    }
    logger.info(
        "Validated MovieLens Latest Small: %d movies, %d ratings, %d users",
        len(movies_df),
        len(ratings_df),
        ratings_df["userId"].nunique(),
    )
    return summary


def _validate_jsonl_gz(path: Path, required_keys: set[str], sample_limit: int = 1000) -> int:
    """Verify gzipped JSONL integrity, count total rows, and check required keys on sample rows."""
    total_rows = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if idx < sample_limit:
                obj = json.loads(line)
                missing = required_keys - set(obj.keys())
                if missing:
                    raise ValueError(f"{path.name} row {idx} missing keys: {sorted(missing)}")
            total_rows += 1

    if total_rows == 0:
        raise ValueError(f"{path.name} contains 0 JSONL records.")
    return total_rows


def download_and_validate_amazon_all_beauty(config: Dict[str, Any]) -> Dict[str, Any]:
    """Download and validate ONLY the All_Beauty category from Amazon Reviews 2023."""
    amz_cfg = config["datasets"]["amazon_all_beauty"]
    if amz_cfg.get("category") != "All_Beauty":
        raise ValueError("Safety guard: Only 'All_Beauty' category is permitted.")

    amz_dir = Path(config["resolved_paths"]["amazon_dir"])
    reviews_path = download_file_stream(amz_cfg["reviews_url"], amz_dir / amz_cfg["reviews_file"])
    meta_path = download_file_stream(amz_cfg["meta_url"], amz_dir / amz_cfg["meta_file"])

    sample_n = int(amz_cfg.get("validation_sample_rows", 1000))
    review_rows = _validate_jsonl_gz(
        reviews_path,
        required_keys={"rating", "title", "text", "asin", "parent_asin", "user_id", "timestamp"},
        sample_limit=sample_n,
    )
    meta_rows = _validate_jsonl_gz(
        meta_path,
        required_keys={"main_category", "title", "parent_asin"},
        sample_limit=sample_n,
    )

    summary = {
        "dataset": "Amazon Reviews 2023 (All_Beauty)",
        "review_rows": review_rows,
        "meta_rows": meta_rows,
        "status": "VALID",
    }
    logger.info(
        "Validated Amazon All_Beauty: %d reviews, %d product metadata records",
        review_rows,
        meta_rows,
    )
    return summary


def download_all_datasets(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Download and validate all 3 required datasets for Phase 1."""
    results = [
        download_and_validate_tmdb(config),
        download_and_validate_movielens(config),
        download_and_validate_amazon_all_beauty(config),
    ]
    return results
