"""Phase 2 tests for preprocessed parquet integrity."""

from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config


def test_processed_outputs_exist_and_nonempty():
    cfg = load_config()
    pdir = Path(cfg["resolved_paths"]["processed_dir"])
    for fname in [
        "tmdb_movies_clean.parquet",
        "movielens_ratings_clean.parquet",
        "amazon_items_clean.parquet",
        "amazon_reviews_clean.parquet",
    ]:
        fpath = pdir / fname
        assert fpath.exists(), f"Missing {fpath}"
        df = pd.read_parquet(fpath)
        assert len(df) > 0, f"Empty dataframe in {fpath}"
