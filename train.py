"""End-to-end training, artifact persistence, and benchmarking pipeline."""

import json
from pathlib import Path
import pandas as pd

from src.data.loader import load_raw_data
from src.evaluation.benchmark import (
    evaluate_recommender,
    run_kmeans_experiment,
    run_svd_experiment,
    save_comparison_outputs,
)
from src.evaluation.metrics import build_relevance_sets
from src.preprocessing.cleaner import (
    create_benchmark_queries,
    preprocess_movies,
    save_processed_data,
)
from src.recommenders import (
    CountRecommender,
    EmbeddingRecommender,
    KMeansRecommender,
    SvdRecommender,
    TfidfRecommender,
)
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("train")


def main() -> None:
    config = load_config()
    seed = config["project"]["random_state"]
    models_root = Path(config["resolved_paths"]["models_dir"])

    # 1. Data Ingestion & Preprocessing
    raw_df = load_raw_data(config)
    clean_df = preprocess_movies(raw_df, config)
    query_movie_ids = create_benchmark_queries(clean_df, config)
    save_processed_data(clean_df, query_movie_ids, config)

    # Map query movie_ids to row indices
    id_to_idx = {int(mid): idx for idx, mid in enumerate(clean_df["movie_id"])}
    query_indices = [id_to_idx[mid] for mid in query_movie_ids if mid in id_to_idx]
    relevance_sets = build_relevance_sets(
        clean_df,
        query_indices,
        min_genre_jaccard=config["evaluation"]["min_genre_jaccard_relevance"],
    )

    # 2. Train & Save All 5 Recommenders
    cv_cfg = config["models"]["countvectorizer"]
    count_rec = CountRecommender(
        max_features=cv_cfg["max_features"],
        stop_words=cv_cfg["stop_words"],
        ngram_range=tuple(cv_cfg["ngram_range"]),
    ).fit(clean_df)
    count_dir = models_root / "countvectorizer"
    count_rec.save(count_dir)

    tfidf_cfg = config["models"]["tfidf"]
    tfidf_rec = TfidfRecommender(
        max_features=tfidf_cfg["max_features"],
        stop_words=tfidf_cfg["stop_words"],
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        sublinear_tf=tfidf_cfg["sublinear_tf"],
    ).fit(clean_df)
    tfidf_dir = models_root / "tfidf"
    tfidf_rec.save(tfidf_dir)

    svd_cfg = config["models"]["svd"]
    svd_rec = SvdRecommender(
        n_components=svd_cfg["n_components"],
        max_features=tfidf_cfg["max_features"],
        stop_words=tfidf_cfg["stop_words"],
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        sublinear_tf=tfidf_cfg["sublinear_tf"],
        random_state=seed,
    ).fit(clean_df)
    svd_dir = models_root / "svd"
    svd_rec.save(svd_dir)

    emb_cfg = config["models"]["embeddings"]
    emb_rec = EmbeddingRecommender(
        model_name=emb_cfg["model_name"],
        batch_size=emb_cfg["batch_size"],
        normalize_embeddings=emb_cfg["normalize_embeddings"],
    ).fit(clean_df)
    emb_dir = models_root / "embeddings"
    emb_rec.save(emb_dir)

    km_cfg = config["models"]["kmeans"]
    kmeans_rec = KMeansRecommender(
        n_clusters=km_cfg["n_clusters"],
        n_init=km_cfg["n_init"],
        max_iter=km_cfg["max_iter"],
        random_state=seed,
        model_name=emb_cfg["model_name"],
    ).fit(clean_df, precomputed_embeddings=emb_rec.normalized_matrix)
    kmeans_dir = models_root / "kmeans"
    kmeans_rec.save(kmeans_dir)

    # 3. Run Sensitivity Experiments (SVD n_components & K-Means K)
    svd_df = run_svd_experiment(clean_df, query_indices, relevance_sets, config)
    kmeans_df = run_kmeans_experiment(clean_df, emb_rec.normalized_matrix, config)

    # 4. Run Full Benchmark Comparison across K=[5, 10]
    models_and_dirs = [
        (count_rec, count_dir),
        (tfidf_rec, tfidf_dir),
        (svd_rec, svd_dir),
        (emb_rec, emb_dir),
        (kmeans_rec, kmeans_dir),
    ]
    comparison_rows = []
    for k in config["evaluation"]["top_k_list"]:
        for model, m_dir in models_and_dirs:
            logger.info("Benchmarking %s at Top-%d", model.name, k)
            row = evaluate_recommender(
                model,
                clean_df,
                query_indices,
                relevance_sets,
                top_k=k,
                model_dir=m_dir,
            )
            comparison_rows.append(row)

    comparison_df = save_comparison_outputs(
        comparison_rows=comparison_rows,
        kmeans_metrics=kmeans_rec.clustering_metrics,
        svd_df=svd_df,
        kmeans_df=kmeans_df,
        config=config,
    )

    logger.info("Training & benchmarking complete! Summary (Top-10):")
    top10_summary = comparison_df[comparison_df["top_k"] == 10]
    print("\n" + top10_summary.to_string(index=False))


if __name__ == "__main__":
    main()
