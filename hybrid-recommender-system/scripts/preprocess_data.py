"""CLI script to run Phase 2 preprocessing on all 3 downloaded datasets."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.preprocessor import (
    preprocess_amazon_all_beauty,
    preprocess_tmdb_and_movielens,
    save_all_processed,
)
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("preprocess_data")


def main() -> int:
    try:
        config = load_config()
        tmdb_clean, ml_ratings = preprocess_tmdb_and_movielens(config)
        amz_items, amz_reviews = preprocess_amazon_all_beauty(config)
        save_all_processed(tmdb_clean, ml_ratings, amz_items, amz_reviews, config)
        return 0
    except Exception as exc:
        logger.exception("Phase 2 preprocessing failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
