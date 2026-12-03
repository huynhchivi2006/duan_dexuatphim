"""Benchmarking runner and figure generator for all 5 recommenders."""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Set
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.evaluation.metrics import (
    f1_at_k,
    intra_list_diversity,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.recommenders.base import BaseRecommender
from src.recommenders.kmeans_recommender import KMeansRecommender
from src.recommenders.svd_recommender import SvdRecommender
from src.utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_recommender(
    recommender: BaseRecommender,
    movies_df: pd.DataFrame,
    query_indices: List[int],
    relevance_sets: Dict[int, Set[int]],
    top_k: int = 10,
    model_dir: Path | None = None,
) -> Dict[str, Any]:
    """Evaluate a single recommender across all benchmark queries."""
    precisions, recalls, f1s, ndcgs, diversities, latencies_ms = [], [], [], [], [], []

    for q_idx in query_indices:
        rel = relevance_sets.get(q_idx, set())
        t0 = time.perf_counter()
        rec_indices, _ = recommender.recommend_by_index(q_idx, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p = precision_at_k(rec_indices, rel, k=top_k)
        r = recall_at_k(rec_indices, rel, k=top_k)
        f1 = f1_at_k(p, r)
        ndcg = ndcg_at_k(rec_indices, rel, k=top_k)
        div = intra_list_diversity(rec_indices, movies_df)

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        ndcgs.append(ndcg)
        diversities.append(div)

    size_mb = recommender.get_artifact_size_mb(model_dir) if model_dir else 0.0

    return {
        "algorithm": recommender.name,
        "top_k": top_k,
        f"precision@{top_k}": round(float(np.mean(precisions)), 4),
        f"recall@{top_k}": round(float(np.mean(recalls)), 4),
        f"f1@{top_k}": round(float(np.mean(f1s)), 4),
        f"ndcg@{top_k}": round(float(np.mean(ndcgs)), 4),
        "intra_list_diversity": round(float(np.mean(diversities)), 4),
        "train_time_sec": round(float(recommender.train_time_sec), 3),
        "avg_query_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "artifact_size_mb": size_mb,
    }


def run_svd_experiment(
    movies_df: pd.DataFrame,
    query_indices: List[int],
    relevance_sets: Dict[int, Set[int]],
    config: Dict[str, Any],
) -> pd.DataFrame:
    """Evaluate TruncatedSVD across multiple n_components values."""
    grid = config["models"]["svd"]["n_components_grid"]
    tfidf_cfg = config["models"]["tfidf"]
    seed = config["project"]["random_state"]
    top_k = config["evaluation"]["default_top_k"]

    rows = []
    for n_comp in grid:
        logger.info("SVD experiment: n_components=%d", n_comp)
        model = SvdRecommender(
            n_components=n_comp,
            max_features=tfidf_cfg["max_features"],
            stop_words=tfidf_cfg["stop_words"],
            ngram_range=tuple(tfidf_cfg["ngram_range"]),
            sublinear_tf=tfidf_cfg["sublinear_tf"],
            random_state=seed,
        ).fit(movies_df)

        metrics = evaluate_recommender(model, movies_df, query_indices, relevance_sets, top_k=top_k)
        metrics["n_components"] = n_comp
        metrics["explained_variance_ratio"] = round(model.explained_variance_ratio_sum, 4)
        rows.append(metrics)

    df = pd.DataFrame(rows)
    out_csv = Path(config["resolved_paths"]["experiments_results"]) / "svd_experiment.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def run_kmeans_experiment(
    movies_df: pd.DataFrame,
    embeddings: np.ndarray,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """Evaluate K-Means clustering across multiple K values using Silhouette, DBI, and CH Index."""
    k_grid = config["models"]["kmeans"]["k_grid"]
    km_cfg = config["models"]["kmeans"]
    seed = config["project"]["random_state"]

    rows = []
    for k in k_grid:
        logger.info("K-Means experiment: K=%d", k)
        model = KMeansRecommender(
            n_clusters=k,
            n_init=km_cfg["n_init"],
            max_iter=km_cfg["max_iter"],
            random_state=seed,
        ).fit(movies_df, precomputed_embeddings=embeddings)

        row = dict(model.clustering_metrics)
        row["train_time_sec"] = round(model.train_time_sec, 3)
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = Path(config["resolved_paths"]["experiments_results"]) / "kmeans_experiment.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def generate_experiment_figures(
    comparison_df: pd.DataFrame,
    svd_df: pd.DataFrame,
    kmeans_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Generate publication-ready matplotlib/seaborn figures for experiments."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Algorithm Recommendation Quality Comparison (K=10)
    df_k10 = comparison_df[comparison_df["top_k"] == 10].copy()
    if not df_k10.empty:
        melted = df_k10.melt(
            id_vars=["algorithm"],
            value_vars=["precision@10", "recall@10", "f1@10", "ndcg@10"],
            var_name="Metric",
            value_name="Score",
        )
        plt.figure(figsize=(10, 5))
        sns.barplot(data=melted, x="algorithm", y="Score", hue="Metric", palette="viridis")
        plt.title("Recommendation Quality Comparison (Top-10)")
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(figures_dir / "algorithm_quality_top10.png", dpi=150)
        plt.close()

        # 2. Latency & Training Time
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        sns.barplot(data=df_k10, x="algorithm", y="train_time_sec", ax=axes[0], palette="Blues_d", hue="algorithm", legend=False)
        axes[0].set_title("Training Time (seconds)")
        axes[0].tick_params(axis="x", rotation=20)

        sns.barplot(data=df_k10, x="algorithm", y="avg_query_latency_ms", ax=axes[1], palette="Oranges_d", hue="algorithm", legend=False)
        axes[1].set_title("Average Query Latency (ms)")
        axes[1].tick_params(axis="x", rotation=20)
        plt.tight_layout()
        plt.savefig(figures_dir / "algorithm_speed.png", dpi=150)
        plt.close()

    # 3. SVD Components Sensitivity
    if not svd_df.empty:
        fig, ax1 = plt.subplots(figsize=(8, 4.5))
        ax1.plot(svd_df["n_components"], svd_df["ndcg@10"], marker="o", label="NDCG@10", color="#1f77b4")
        ax1.plot(svd_df["n_components"], svd_df["precision@10"], marker="s", label="Precision@10", color="#2ca02c")
        ax1.set_xlabel("TruncatedSVD n_components")
        ax1.set_ylabel("Recommendation Score")
        ax1.legend(loc="upper left")

        ax2 = ax1.twinx()
        ax2.plot(svd_df["n_components"], svd_df["explained_variance_ratio"], marker="^", linestyle="--", color="#d62728", label="Explained Variance")
        ax2.set_ylabel("Explained Variance Ratio")
        ax2.legend(loc="lower right")

        plt.title("TruncatedSVD: Components vs Quality & Explained Variance")
        plt.tight_layout()
        plt.savefig(figures_dir / "svd_components_analysis.png", dpi=150)
        plt.close()

    # 4. K-Means Cluster Optimization
    if not kmeans_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        sns.lineplot(data=kmeans_df, x="n_clusters", y="silhouette_score", marker="o", ax=axes[0])
        axes[0].set_title("Silhouette Score (Higher = Better)")
        sns.lineplot(data=kmeans_df, x="n_clusters", y="davies_bouldin_index", marker="o", ax=axes[1], color="orange")
        axes[1].set_title("Davies-Bouldin Index (Lower = Better)")
        sns.lineplot(data=kmeans_df, x="n_clusters", y="calinski_harabasz_index", marker="o", ax=axes[2], color="green")
        axes[2].set_title("Calinski-Harabasz Index (Higher = Better)")
        plt.tight_layout()
        plt.savefig(figures_dir / "kmeans_k_selection.png", dpi=150)
        plt.close()


def save_comparison_outputs(
    comparison_rows: List[Dict[str, Any]],
    kmeans_metrics: Dict[str, Any],
    svd_df: pd.DataFrame,
    kmeans_df: pd.DataFrame,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """Save comparison tables, clustering summary JSON, and experiment charts."""
    results_dir = Path(config["resolved_paths"]["experiments_results"])
    figures_dir = Path(config["resolved_paths"]["experiments_figures"])
    results_dir.mkdir(parents=True, exist_ok=True)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(results_dir / "algorithm_comparison.csv", index=False)

    with open(results_dir / "clustering_metrics.json", "w", encoding="utf-8") as f:
        json.dump(kmeans_metrics, f, indent=2)

    generate_experiment_figures(comparison_df, svd_df, kmeans_df, figures_dir)
    logger.info("Saved comparison results and figures to %s and %s", results_dir, figures_dir)
    return comparison_df
