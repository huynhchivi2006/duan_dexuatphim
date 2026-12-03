"""Download, validate, and merge raw TMDB 5000 datasets."""

from pathlib import Path
from typing import Any, Dict, Tuple
import pandas as pd
import requests

from src.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_MOVIES_COLS = {
    "id",
    "title",
    "genres",
    "overview",
    "keywords",
    "vote_average",
    "vote_count",
    "release_date",
}
REQUIRED_CREDITS_COLS = {"movie_id", "title", "cast", "crew"}


def _download_file(url: str, fallback_url: str | None, dest: Path) -> None:
    """Download a file from primary URL, falling back if needed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt_url in [u for u in (url, fallback_url) if u]:
        try:
            logger.info("Downloading %s -> %s", attempt_url, dest)
            resp = requests.get(attempt_url, timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
            logger.info("Saved %s (%.2f MB)", dest.name, len(resp.content) / (1024 * 1024))
            return
        except Exception as exc:
            logger.warning("Download failed from %s: %s", attempt_url, exc)
    raise RuntimeError(f"Could not download {dest.name} from any configured URL.")


def ensure_raw_data(config: Dict[str, Any]) -> Tuple[Path, Path]:
    """Ensure raw TMDB CSV files exist locally, downloading if absent."""
    paths = config["resolved_paths"]
    urls = config["data"]["download_urls"]

    movies_path = Path(paths["raw_movies"])
    credits_path = Path(paths["raw_credits"])

    if not movies_path.exists():
        _download_file(urls["movies"], urls.get("movies_fallback"), movies_path)
    if not credits_path.exists():
        _download_file(urls["credits"], urls.get("credits_fallback"), credits_path)

    return movies_path, credits_path


def validate_raw_frames(movies_df: pd.DataFrame, credits_df: pd.DataFrame) -> None:
    """Validate that required columns exist and frames are non-empty."""
    if movies_df.empty or credits_df.empty:
        raise ValueError("Raw TMDB dataset is empty.")

    missing_m = REQUIRED_MOVIES_COLS - set(movies_df.columns)
    missing_c = REQUIRED_CREDITS_COLS - set(credits_df.columns)
    if missing_m:
        raise ValueError(f"tmdb_5000_movies.csv missing columns: {sorted(missing_m)}")
    if missing_c:
        raise ValueError(f"tmdb_5000_credits.csv missing columns: {sorted(missing_c)}")


def load_raw_data(config: Dict[str, Any]) -> pd.DataFrame:
    """Load and merge TMDB 5000 movies and credits CSVs into a single DataFrame."""
    movies_path, credits_path = ensure_raw_data(config)
    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path)
    validate_raw_frames(movies_df, credits_df)

    # Merge on movie_id == id; keep title from movies_df
    credits_trimmed = credits_df[["movie_id", "cast", "crew"]].drop_duplicates(subset=["movie_id"])
    merged = movies_df.merge(
        credits_trimmed,
        left_on="id",
        right_on="movie_id",
        how="inner",
    )
    logger.info("Loaded and merged raw TMDB dataset: %d rows, %d columns", len(merged), merged.shape[1])
    return merged
