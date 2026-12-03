"""Train and evaluate Hybrid Recommender models on Movies (TMDB+MovieLens) and Products (Amazon All_Beauty)."""

import json
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluator import evaluate_domain_models, temporal_user_split
from src.recommenders.collaborative import CollaborativeFilteringModel
from src.recommenders.content_models import DomainContentEngine
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("train_and_evaluate")


def main() -> int:
    config = load_config()
    seed = config["project"]["random_state"]
    proc_dir = Path(config["resolved_paths"]["processed_dir"])
    models_dir = Path(config["resolved_paths"]["models_dir"])
    results_dir = PROJECT_ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # === 1. MOVIES DOMAIN (TMDB 5000 + MovieLens Latest Small) ===
    logger.info("=== Training Movies Domain (TMDB + MovieLens) ===")
    movies_df = pd.read_parquet(proc_dir / "tmdb_movies_clean.parquet")
    ml_ratings = pd.read_parquet(proc_dir / "movielens_ratings_clean.parquet")

    ml_train, ml_truth = temporal_user_split(ml_ratings, item_id_col="movie_id", min_user_interactions=5, holdout_n=2)
    movie_content = DomainContentEngine(id_col="movie_id", random_state=seed, svd_components=150, n_clusters=20).fit(movies_df)
    movie_cf_eval = CollaborativeFilteringModel(item_id_col="movie_id", n_factors=50, random_state=seed).fit(
        ml_train, movies_df["movie_id"].tolist()
    )
    movie_bench = evaluate_domain_models(
        movies_df, ml_train, ml_truth, movie_content, movie_cf_eval, item_id_col="movie_id", top_k=10
    )
    movie_bench.to_csv(results_dir / "hybrid_benchmark_movies.csv", index=False)

    # Fit full CF model for serving in UI and save artifacts
    movie_cf_full = CollaborativeFilteringModel(item_id_col="movie_id", n_factors=50, random_state=seed).fit(
        ml_ratings, movies_df["movie_id"].tolist()
    )
    movie_content.save(models_dir / "movies" / "content")
    movie_cf_full.save(models_dir / "movies" / "cf")
    logger.info("Movies Benchmark (Top-10):\n%s", movie_bench.to_string(index=False))

    # === 2. PRODUCTS DOMAIN (Amazon Reviews 2023 - All_Beauty) ===
    logger.info("=== Training Products Domain (Amazon All_Beauty) ===")
    amz_items = pd.read_parquet(proc_dir / "amazon_items_clean.parquet")
    amz_reviews = pd.read_parquet(proc_dir / "amazon_reviews_clean.parquet")

    amz_train, amz_truth = temporal_user_split(amz_reviews, item_id_col="item_id", min_user_interactions=4, holdout_n=1)
    amz_content = DomainContentEngine(id_col="item_id", random_state=seed, svd_components=150, n_clusters=16).fit(amz_items)
    amz_cf_eval = CollaborativeFilteringModel(item_id_col="item_id", n_factors=40, random_state=seed).fit(
        amz_train, amz_items["item_id"].tolist()
    )
    amz_bench = evaluate_domain_models(
        amz_items, amz_train, amz_truth, amz_content, amz_cf_eval, item_id_col="item_id", top_k=10
    )
    amz_bench.to_csv(results_dir / "hybrid_benchmark_amazon.csv", index=False)

    amz_cf_full = CollaborativeFilteringModel(item_id_col="item_id", n_factors=40, random_state=seed).fit(
        amz_reviews, amz_items["item_id"].tolist()
    )
    amz_content.save(models_dir / "amazon" / "content")
    amz_cf_full.save(models_dir / "amazon" / "cf")
    logger.info("Amazon All_Beauty Benchmark (Top-10):\n%s", amz_bench.to_string(index=False))

    with open(results_dir / "clustering_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "movies": movie_content.clustering_metrics,
                "amazon_all_beauty": amz_content.clustering_metrics,
            },
            f,
            indent=2,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
