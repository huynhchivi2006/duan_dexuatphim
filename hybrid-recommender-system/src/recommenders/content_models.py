"""Unified Content-Based & Semantic Embedding engine (Count, TF-IDF, SVD, Embeddings, K-Means)."""

from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize


METHODS = [
    "CountVectorizer",
    "TF-IDF",
    "TF-IDF + TruncatedSVD",
    "Sentence Embeddings",
    "Embeddings + K-Means",
]


class DomainContentEngine:
    """Fits and serves all 5 content/semantic algorithms for a given item catalog."""

    def __init__(self, id_col: str, random_state: int = 42, svd_components: int = 150, n_clusters: int = 18) -> None:
        self.id_col = id_col
        self.random_state = random_state
        self.svd_components = svd_components
        self.n_clusters = n_clusters

        self.items_df: pd.DataFrame | None = None
        self.id_to_idx: Dict[Any, int] = {}
        self.matrices: Dict[str, Any] = {}
        self.kmeans_labels: np.ndarray | None = None
        self.coords_2d: np.ndarray | None = None
        self.clustering_metrics: Dict[str, float] = {}
        self.train_times: Dict[str, float] = {}

    def fit(self, items_df: pd.DataFrame, embedding_model_name: str = "all-MiniLM-L6-v2") -> "DomainContentEngine":
        self.items_df = items_df.reset_index(drop=True)
        self.id_to_idx = {val: idx for idx, val in enumerate(self.items_df[self.id_col])}
        bow_texts = self.items_df["bow_text"].fillna("").astype(str).tolist()
        sem_texts = self.items_df["semantic_text"].fillna("").astype(str).tolist()

        # 1. CountVectorizer
        t0 = time.perf_counter()
        cv = CountVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2))
        self.matrices["CountVectorizer"] = normalize(cv.fit_transform(bow_texts), norm="l2", axis=1).astype(np.float32)
        self.train_times["CountVectorizer"] = round(time.perf_counter() - t0, 3)

        # 2. TF-IDF
        t0 = time.perf_counter()
        tfidf = TfidfVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        tfidf_mat = normalize(tfidf.fit_transform(bow_texts), norm="l2", axis=1).astype(np.float32)
        self.matrices["TF-IDF"] = tfidf_mat
        self.train_times["TF-IDF"] = round(time.perf_counter() - t0, 3)

        # 3. TF-IDF + TruncatedSVD
        t0 = time.perf_counter()
        n_comp = min(self.svd_components, max(1, tfidf_mat.shape[1] - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        self.matrices["TF-IDF + TruncatedSVD"] = normalize(svd.fit_transform(tfidf_mat), norm="l2", axis=1).astype(np.float32)
        self.train_times["TF-IDF + TruncatedSVD"] = round(time.perf_counter() - t0, 3)

        # 4. Sentence Embeddings
        t0 = time.perf_counter()
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(embedding_model_name)
        emb = st_model.encode(sem_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        emb_mat = normalize(np.asarray(emb, dtype=np.float32), norm="l2", axis=1)
        self.matrices["Sentence Embeddings"] = emb_mat
        self.train_times["Sentence Embeddings"] = round(time.perf_counter() - t0, 3)

        # 5. Embeddings + K-Means
        t0 = time.perf_counter()
        eff_k = min(self.n_clusters, max(2, len(self.items_df) - 1))
        km = KMeans(n_clusters=eff_k, n_init=10, random_state=self.random_state)
        self.kmeans_labels = km.fit_predict(emb_mat)
        self.matrices["Embeddings + K-Means"] = emb_mat
        if len(set(self.kmeans_labels)) > 1 and len(self.items_df) > eff_k:
            self.clustering_metrics = {
                "n_clusters": int(eff_k),
                "silhouette_score": round(float(silhouette_score(emb_mat, self.kmeans_labels, metric="cosine")), 4),
                "davies_bouldin_index": round(float(davies_bouldin_score(emb_mat, self.kmeans_labels)), 4),
                "calinski_harabasz_index": round(float(calinski_harabasz_score(emb_mat, self.kmeans_labels)), 2),
            }
        pca = PCA(n_components=2, random_state=self.random_state)
        self.coords_2d = pca.fit_transform(emb_mat).astype(np.float32)
        self.train_times["Embeddings + K-Means"] = round(time.perf_counter() - t0, 3)
        return self

    def similarity_vector_for_profile(self, liked_indices: List[int], method: str = "Sentence Embeddings") -> np.ndarray:
        """Compute cosine similarity between an averaged user-liked profile vector and all items."""
        mat = self.matrices[method]
        if not liked_indices:
            return np.zeros(len(self.items_df), dtype=np.float32)

        if sparse.issparse(mat):
            vec = np.asarray(mat[liked_indices].mean(axis=0)).ravel()
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            sims = (mat @ vec).ravel()
        else:
            vec = mat[liked_indices].mean(axis=0)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            sims = mat @ vec
        return np.asarray(sims, dtype=np.float32)

    def recommend_similar(self, item_idx: int, method: str = "Sentence Embeddings", top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        sims = self.similarity_vector_for_profile([item_idx], method=method)
        sims[item_idx] = -np.inf

        if method == "Embeddings + K-Means" and self.kmeans_labels is not None:
            same_cluster = np.where((self.kmeans_labels == self.kmeans_labels[item_idx]) & (np.arange(len(sims)) != item_idx))[0]
            sorted_c = same_cluster[np.argsort(sims[same_cluster])[::-1]]
            if len(sorted_c) >= top_k:
                chosen = sorted_c[:top_k]
                return chosen, sims[chosen]
            other = np.where((self.kmeans_labels != self.kmeans_labels[item_idx]) & (np.arange(len(sims)) != item_idx))[0]
            sorted_o = other[np.argsort(sims[other])[::-1]][: top_k - len(sorted_c)]
            chosen = np.concatenate([sorted_c, sorted_o])
            return chosen, sims[chosen]

        k = min(top_k, len(sims) - 1)
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return top_idx, sims[top_idx]

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(out_dir / "count_matrix.npz", self.matrices["CountVectorizer"])
        sparse.save_npz(out_dir / "tfidf_matrix.npz", self.matrices["TF-IDF"])
        np.save(out_dir / "svd_matrix.npy", self.matrices["TF-IDF + TruncatedSVD"])
        np.save(out_dir / "emb_matrix.npy", self.matrices["Sentence Embeddings"])
        np.save(out_dir / "kmeans_labels.npy", self.kmeans_labels)
        np.save(out_dir / "coords_2d.npy", self.coords_2d)
        joblib.dump(
            {
                "id_col": self.id_col,
                "random_state": self.random_state,
                "svd_components": self.svd_components,
                "n_clusters": self.n_clusters,
                "clustering_metrics": self.clustering_metrics,
                "train_times": self.train_times,
            },
            out_dir / "meta.joblib",
        )

    @classmethod
    def load(cls, in_dir: Path, items_df: pd.DataFrame) -> "DomainContentEngine":
        meta = joblib.load(in_dir / "meta.joblib")
        inst = cls(
            id_col=meta["id_col"],
            random_state=meta["random_state"],
            svd_components=meta["svd_components"],
            n_clusters=meta["n_clusters"],
        )
        inst.items_df = items_df.reset_index(drop=True)
        inst.id_to_idx = {val: idx for idx, val in enumerate(inst.items_df[inst.id_col])}
        inst.matrices["CountVectorizer"] = sparse.load_npz(in_dir / "count_matrix.npz")
        inst.matrices["TF-IDF"] = sparse.load_npz(in_dir / "tfidf_matrix.npz")
        inst.matrices["TF-IDF + TruncatedSVD"] = np.load(in_dir / "svd_matrix.npy")
        emb = np.load(in_dir / "emb_matrix.npy")
        inst.matrices["Sentence Embeddings"] = emb
        inst.matrices["Embeddings + K-Means"] = emb
        inst.kmeans_labels = np.load(in_dir / "kmeans_labels.npy")
        inst.coords_2d = np.load(in_dir / "coords_2d.npy")
        inst.clustering_metrics = meta["clustering_metrics"]
        inst.train_times = meta["train_times"]
        return inst
