"""Sentence Transformers semantic embedding + Cosine Similarity recommender."""

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.recommenders.base import BaseRecommender


class EmbeddingRecommender(BaseRecommender):
    """Semantic recommender using SentenceTransformer (all-MiniLM-L6-v2) embeddings."""

    name = "Sentence Embeddings"

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        normalize_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

    def fit(self, movies_df: pd.DataFrame, precomputed_embeddings: np.ndarray | None = None) -> "EmbeddingRecommender":
        t0 = time.perf_counter()
        self._build_index(movies_df)

        if precomputed_embeddings is not None:
            emb = np.asarray(precomputed_embeddings, dtype=np.float32)
        else:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            texts = self.movies_df["semantic_text"].astype(str).tolist()
            emb = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=self.normalize_embeddings,
            )
            emb = np.asarray(emb, dtype=np.float32)

        self.normalized_matrix = normalize(emb, norm="l2", axis=1).astype(np.float32)
        self.train_time_sec = time.perf_counter() - t0
        return self

    def save(self, model_dir: str | Path) -> None:
        out_dir = Path(model_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "embeddings.npy", self.normalized_matrix)
        joblib.dump(
            {
                "model_name": self.model_name,
                "batch_size": self.batch_size,
                "normalize_embeddings": self.normalize_embeddings,
                "train_time_sec": self.train_time_sec,
            },
            out_dir / "meta.joblib",
        )

    @classmethod
    def load(cls, model_dir: str | Path, movies_df: pd.DataFrame) -> "EmbeddingRecommender":
        in_dir = Path(model_dir)
        embeddings = np.load(in_dir / "embeddings.npy")
        meta = joblib.load(in_dir / "meta.joblib")

        instance = cls(
            model_name=meta.get("model_name", "all-MiniLM-L6-v2"),
            batch_size=int(meta.get("batch_size", 64)),
            normalize_embeddings=bool(meta.get("normalize_embeddings", True)),
        )
        instance._build_index(movies_df)
        instance.normalized_matrix = embeddings
        instance.train_time_sec = float(meta.get("train_time_sec", 0.0))
        return instance
