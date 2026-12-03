"""TF-IDF + TruncatedSVD (Latent Semantic Analysis) movie recommender."""

from pathlib import Path
import time
from typing import Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.recommenders.base import BaseRecommender


class SvdRecommender(BaseRecommender):
    """Content-based recommender using TF-IDF reduced via TruncatedSVD + L2 normalization."""

    name = "TF-IDF + TruncatedSVD"

    def __init__(
        self,
        n_components: int = 200,
        max_features: int = 10000,
        stop_words: str = "english",
        ngram_range: Tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.n_components = n_components
        self.max_features = max_features
        self.stop_words = stop_words
        self.ngram_range = tuple(ngram_range)
        self.sublinear_tf = sublinear_tf
        self.random_state = random_state

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            stop_words=self.stop_words,
            ngram_range=self.ngram_range,
            sublinear_tf=self.sublinear_tf,
        )
        self.svd = TruncatedSVD(
            n_components=self.n_components,
            random_state=self.random_state,
        )
        self.explained_variance_ratio_sum: float = 0.0

    def fit(self, movies_df: pd.DataFrame) -> "SvdRecommender":
        t0 = time.perf_counter()
        self._build_index(movies_df)
        tfidf_matrix = self.vectorizer.fit_transform(self.movies_df["bow_text"])

        # Guard if dataset/vocab is smaller than requested n_components (e.g. in unit tests)
        effective_components = min(self.n_components, max(1, tfidf_matrix.shape[1] - 1))
        if effective_components != self.svd.n_components:
            self.svd = TruncatedSVD(
                n_components=effective_components,
                random_state=self.random_state,
            )

        latent = self.svd.fit_transform(tfidf_matrix)
        self.explained_variance_ratio_sum = float(self.svd.explained_variance_ratio_.sum())
        self.normalized_matrix = normalize(latent, norm="l2", axis=1).astype(np.float32)
        self.train_time_sec = time.perf_counter() - t0
        return self

    def save(self, model_dir: str | Path) -> None:
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, out_dir / "vectorizer.joblib")
        joblib.dump(self.svd, out_dir / "svd.joblib")
        np.save(out_dir / "latent_matrix.npy", self.normalized_matrix)
        joblib.dump(
            {
                "train_time_sec": self.train_time_sec,
                "explained_variance_ratio_sum": self.explained_variance_ratio_sum,
                "n_components": self.svd.n_components,
                "random_state": self.random_state,
            },
            out_dir / "meta.joblib",
        )

    @classmethod
    def load(cls, model_dir: str | Path, movies_df: pd.DataFrame) -> "SvdRecommender":
        in_dir = Path(model_dir)
        vectorizer = joblib.load(in_dir / "vectorizer.joblib")
        svd = joblib.load(in_dir / "svd.joblib")
        latent_matrix = np.load(in_dir / "latent_matrix.npy")
        meta = joblib.load(in_dir / "meta.joblib")

        instance = cls(
            n_components=int(meta.get("n_components", svd.n_components)),
            max_features=vectorizer.max_features,
            stop_words=vectorizer.stop_words,
            ngram_range=vectorizer.ngram_range,
            sublinear_tf=vectorizer.sublinear_tf,
            random_state=int(meta.get("random_state", 42)),
        )
        instance._build_index(movies_df)
        instance.vectorizer = vectorizer
        instance.svd = svd
        instance.normalized_matrix = latent_matrix
        instance.train_time_sec = float(meta.get("train_time_sec", 0.0))
        instance.explained_variance_ratio_sum = float(meta.get("explained_variance_ratio_sum", 0.0))
        return instance
