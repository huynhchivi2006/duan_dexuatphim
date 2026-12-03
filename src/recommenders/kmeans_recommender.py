"""Sentence Embeddings + K-Means Clustering + In-Cluster Semantic Ranking recommender."""

from pathlib import Path
import time
from typing import Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

from src.recommenders.base import BaseRecommender


class KMeansRecommender(BaseRecommender):
    """Hybrid semantic recommender: K-Means clustering on embeddings + cosine ranking within cluster."""

    name = "Embeddings + K-Means"

    def __init__(
        self,
        n_clusters: int = 20,
        n_init: int = 10,
        max_iter: int = 300,
        random_state: int = 42,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        super().__init__()
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.model_name = model_name

        self.kmeans: KMeans | None = None
        self.labels_: np.ndarray | None = None
        self.coords_2d: np.ndarray | None = None
        self.clustering_metrics: dict = {}

    def fit(
        self,
        movies_df: pd.DataFrame,
        precomputed_embeddings: np.ndarray | None = None,
    ) -> "KMeansRecommender":
        t0 = time.perf_counter()
        self._build_index(movies_df)

        if precomputed_embeddings is not None:
            emb = np.asarray(precomputed_embeddings, dtype=np.float32)
        else:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            emb = model.encode(
                self.movies_df["semantic_text"].astype(str).tolist(),
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            emb = np.asarray(emb, dtype=np.float32)

        self.normalized_matrix = normalize(emb, norm="l2", axis=1).astype(np.float32)

        effective_k = min(self.n_clusters, max(2, len(self.movies_df) - 1))
        self.kmeans = KMeans(
            n_clusters=effective_k,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.labels_ = self.kmeans.fit_predict(self.normalized_matrix)

        # Compute clustering quality metrics
        if len(set(self.labels_)) > 1 and len(self.movies_df) > effective_k:
            self.clustering_metrics = {
                "n_clusters": int(effective_k),
                "silhouette_score": float(silhouette_score(self.normalized_matrix, self.labels_, metric="cosine")),
                "davies_bouldin_index": float(davies_bouldin_score(self.normalized_matrix, self.labels_)),
                "calinski_harabasz_index": float(calinski_harabasz_score(self.normalized_matrix, self.labels_)),
                "inertia": float(self.kmeans.inertia_),
            }
        else:
            self.clustering_metrics = {"n_clusters": int(effective_k)}

        # Precompute 2D PCA projection for visualization
        pca = PCA(n_components=2, random_state=self.random_state)
        self.coords_2d = pca.fit_transform(self.normalized_matrix).astype(np.float32)
        self.train_time_sec = time.perf_counter() - t0
        return self

    def recommend_by_index(self, idx: int, top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Rank movies inside the same K-Means cluster by cosine similarity; fallback globally if cluster < top_k."""
        if self.labels_ is None or self.normalized_matrix is None:
            raise RuntimeError("KMeansRecommender is not fitted.")

        sims = self._compute_similarities(idx)
        sims[idx] = -np.inf

        query_cluster = self.labels_[idx]
        same_cluster_mask = (self.labels_ == query_cluster)
        same_cluster_mask[idx] = False

        cluster_indices = np.where(same_cluster_mask)[0]
        sorted_cluster = cluster_indices[np.argsort(sims[cluster_indices])[::-1]]

        if len(sorted_cluster) >= top_k:
            chosen = sorted_cluster[:top_k]
            return chosen, sims[chosen]

        # Fallback: fill remaining slots from outside the cluster using global semantic similarity
        remaining_needed = min(top_k, len(sims) - 1) - len(sorted_cluster)
        other_mask = ~same_cluster_mask
        other_mask[idx] = False
        other_indices = np.where(other_mask)[0]
        sorted_other = other_indices[np.argsort(sims[other_indices])[::-1]][:remaining_needed]

        chosen = np.concatenate([sorted_cluster, sorted_other])
        return chosen, sims[chosen]

    def recommend(self, title: str, top_k: int = 10) -> pd.DataFrame:
        idx = self.resolve_movie_index(title)
        top_idx, top_scores = self.recommend_by_index(idx, top_k=top_k)

        cols = [
            "movie_id",
            "title",
            "genres_str",
            "director",
            "vote_average",
            "vote_count",
            "release_year",
            "overview",
        ]
        result = self.movies_df.iloc[top_idx][cols].copy().reset_index(drop=True)
        result["similarity_score"] = np.round(top_scores.astype(float), 4)
        result["cluster_id"] = self.labels_[top_idx]
        result["same_cluster"] = self.labels_[top_idx] == self.labels_[idx]
        return result

    def get_cluster_movies(self, cluster_id: int) -> pd.DataFrame:
        """Return all movies belonging to a given cluster_id."""
        if self.labels_ is None or self.movies_df is None:
            raise RuntimeError("KMeansRecommender is not fitted.")
        mask = self.labels_ == cluster_id
        cols = ["movie_id", "title", "genres_str", "director", "vote_average", "vote_count", "release_year"]
        return self.movies_df.loc[mask, cols].sort_values("vote_count", ascending=False).reset_index(drop=True)

    def save(self, model_dir: str | Path) -> None:
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.kmeans, out_dir / "kmeans.joblib")
        np.save(out_dir / "labels.npy", self.labels_)
        np.save(out_dir / "coords_2d.npy", self.coords_2d)
        np.save(out_dir / "embeddings.npy", self.normalized_matrix)
        joblib.dump(
            {
                "n_clusters": self.n_clusters,
                "n_init": self.n_init,
                "max_iter": self.max_iter,
                "random_state": self.random_state,
                "model_name": self.model_name,
                "train_time_sec": self.train_time_sec,
                "clustering_metrics": self.clustering_metrics,
            },
            out_dir / "meta.joblib",
        )

    @classmethod
    def load(cls, model_dir: str | Path, movies_df: pd.DataFrame) -> "KMeansRecommender":
        in_dir = Path(model_dir)
        kmeans = joblib.load(in_dir / "kmeans.joblib")
        labels = np.load(in_dir / "labels.npy")
        coords_2d = np.load(in_dir / "coords_2d.npy")
        embeddings = np.load(in_dir / "embeddings.npy")
        meta = joblib.load(in_dir / "meta.joblib")

        instance = cls(
            n_clusters=int(meta.get("n_clusters", 20)),
            n_init=int(meta.get("n_init", 10)),
            max_iter=int(meta.get("max_iter", 300)),
            random_state=int(meta.get("random_state", 42)),
            model_name=meta.get("model_name", "all-MiniLM-L6-v2"),
        )
        instance._build_index(movies_df)
        instance.kmeans = kmeans
        instance.labels_ = labels
        instance.coords_2d = coords_2d
        instance.normalized_matrix = embeddings
        instance.train_time_sec = float(meta.get("train_time_sec", 0.0))
        instance.clustering_metrics = meta.get("clustering_metrics", {})
        return instance
