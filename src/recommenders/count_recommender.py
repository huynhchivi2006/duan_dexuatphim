"""CountVectorizer + Cosine Similarity movie recommender."""

from pathlib import Path
import time
from typing import Tuple
import joblib
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from src.recommenders.base import BaseRecommender


class CountRecommender(BaseRecommender):
    """Content-based recommender using Bag-of-Words (CountVectorizer) and Cosine Similarity."""

    name = "CountVectorizer"

    def __init__(
        self,
        max_features: int = 10000,
        stop_words: str = "english",
        ngram_range: Tuple[int, int] = (1, 2),
    ) -> None:
        super().__init__()
        self.max_features = max_features
        self.stop_words = stop_words
        self.ngram_range = tuple(ngram_range)
        self.vectorizer = CountVectorizer(
            max_features=self.max_features,
            stop_words=self.stop_words,
            ngram_range=self.ngram_range,
        )

    def fit(self, movies_df: pd.DataFrame) -> "CountRecommender":
        t0 = time.perf_counter()
        self._build_index(movies_df)
        matrix = self.vectorizer.fit_transform(self.movies_df["bow_text"])
        self.normalized_matrix = normalize(matrix, norm="l2", axis=1).astype("float32")
        self.train_time_sec = time.perf_counter() - t0
        return self

    def save(self, model_dir: str | Path) -> None:
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, out_dir / "vectorizer.joblib")
        sparse.save_npz(out_dir / "matrix.npz", self.normalized_matrix)
        joblib.dump({"train_time_sec": self.train_time_sec}, out_dir / "meta.joblib")

    @classmethod
    def load(cls, model_dir: str | Path, movies_df: pd.DataFrame) -> "CountRecommender":
        in_dir = Path(model_dir)
        vectorizer = joblib.load(in_dir / "vectorizer.joblib")
        matrix = sparse.load_npz(in_dir / "matrix.npz")
        meta = joblib.load(in_dir / "meta.joblib")

        instance = cls(
            max_features=vectorizer.max_features,
            stop_words=vectorizer.stop_words,
            ngram_range=vectorizer.ngram_range,
        )
        instance._build_index(movies_df)
        instance.vectorizer = vectorizer
        instance.normalized_matrix = matrix
        instance.train_time_sec = float(meta.get("train_time_sec", 0.0))
        return instance
