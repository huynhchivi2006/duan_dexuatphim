"""Abstract base class and shared retrieval logic for all movie recommenders."""

from abc import ABC, abstractmethod
import difflib
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import sparse


class MovieNotFoundError(KeyError):
    """Raised when a queried movie title does not exist in the dataset."""

    def __init__(self, title: str, suggestions: List[str] | None = None):
        self.title = title
        self.suggestions = suggestions or []
        msg = f"Movie '{title}' not found in dataset."
        if self.suggestions:
            msg += f" Did you mean: {', '.join(self.suggestions)}?"
        super().__init__(msg)


class BaseRecommender(ABC):
    """Unified interface for content-based and semantic movie recommenders."""

    name: str = "BaseRecommender"

    def __init__(self) -> None:
        self.movies_df: pd.DataFrame | None = None
        self.title_to_idx: Dict[str, int] = {}
        self.lower_title_to_idx: Dict[str, int] = {}
        self.id_to_idx: Dict[int, int] = {}
        self.normalized_matrix: np.ndarray | sparse.csr_matrix | None = None
        self.train_time_sec: float = 0.0

    def _build_index(self, movies_df: pd.DataFrame) -> None:
        """Build fast lookup tables for movie titles and IDs."""
        self.movies_df = movies_df.reset_index(drop=True)
        self.title_to_idx = {
            str(t): idx for idx, t in enumerate(self.movies_df["title"])
        }
        self.lower_title_to_idx = {
            str(t).strip().lower(): idx for idx, t in enumerate(self.movies_df["title"])
        }
        self.id_to_idx = {
            int(mid): idx for idx, mid in enumerate(self.movies_df["movie_id"])
        }

    def resolve_movie_index(self, title: str) -> int:
        """Resolve a movie title (exact or case-insensitive) to its row index."""
        if self.movies_df is None:
            raise RuntimeError(f"{self.name} has not been fitted or loaded.")

        cleaned = str(title).strip()
        if cleaned in self.title_to_idx:
            return self.title_to_idx[cleaned]
        lowered = cleaned.lower()
        if lowered in self.lower_title_to_idx:
            return self.lower_title_to_idx[lowered]

        suggestions = difflib.get_close_matches(
            cleaned, list(self.title_to_idx.keys()), n=5, cutoff=0.45
        )
        raise MovieNotFoundError(title, suggestions=suggestions)

    def search_titles(self, query: str, limit: int = 10) -> List[str]:
        """Return titles matching a substring query (case-insensitive)."""
        if self.movies_df is None:
            return []
        q = str(query).strip().lower()
        if not q:
            return self.movies_df["title"].head(limit).tolist()
        matches = [t for t in self.movies_df["title"] if q in str(t).lower()]
        return matches[:limit]

    @abstractmethod
    def fit(self, movies_df: pd.DataFrame) -> "BaseRecommender":
        """Fit the model on preprocessed movies DataFrame."""

    def _compute_similarities(self, idx: int) -> np.ndarray:
        """Compute cosine similarity between movie at idx and all movies."""
        if self.normalized_matrix is None:
            raise RuntimeError(f"{self.name} feature matrix is not initialized.")
        vec = self.normalized_matrix[idx]
        if sparse.issparse(self.normalized_matrix):
            sims = (self.normalized_matrix @ vec.T).toarray().ravel()
        else:
            sims = self.normalized_matrix @ vec
        return np.asarray(sims, dtype=np.float32)

    def recommend_by_index(self, idx: int, top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Return (indices, similarity_scores) for top_k most similar movies."""
        sims = self._compute_similarities(idx)
        sims[idx] = -np.inf  # Exclude query movie itself
        k = min(top_k, len(sims) - 1)
        if k <= 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)

        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return top_idx, sims[top_idx]

    def recommend(self, title: str, top_k: int = 10) -> pd.DataFrame:
        """Recommend top_k movies similar to the given movie title."""
        idx = self.resolve_movie_index(title)
        top_idx, top_scores = self.recommend_by_index(idx, top_k=top_k)
        return self._format_recommendations(top_idx, top_scores)

    def recommend_for_profile(self, liked_titles: List[str], top_k: int = 10) -> pd.DataFrame:
        """Recommend personalized top_k movies from a user's list of liked movies."""
        if not liked_titles:
            raise ValueError("Please provide at least one liked movie title.")
        if self.normalized_matrix is None:
            raise RuntimeError(f"{self.name} feature matrix is not initialized.")

        liked_indices = [self.resolve_movie_index(t) for t in liked_titles]
        unique_indices = list(dict.fromkeys(liked_indices))

        if sparse.issparse(self.normalized_matrix):
            profile_vec = np.asarray(self.normalized_matrix[unique_indices].mean(axis=0)).ravel()
            norm = np.linalg.norm(profile_vec)
            if norm > 0:
                profile_vec = profile_vec / norm
            sims = (self.normalized_matrix @ profile_vec).ravel()
        else:
            profile_vec = self.normalized_matrix[unique_indices].mean(axis=0)
            norm = np.linalg.norm(profile_vec)
            if norm > 0:
                profile_vec = profile_vec / norm
            sims = self.normalized_matrix @ profile_vec

        sims = np.asarray(sims, dtype=np.float32)
        sims[unique_indices] = -np.inf

        k = min(top_k, len(sims) - len(unique_indices))
        if k <= 0:
            return pd.DataFrame()
        top_idx = np.argpartition(sims, -k)[-k:]
        top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return self._format_recommendations(top_idx, sims[top_idx])

    def _format_recommendations(self, top_idx: np.ndarray, top_scores: np.ndarray) -> pd.DataFrame:
        """Format recommendation rows consistently."""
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
        return result

    def get_similarity(self, title_a: str, title_b: str) -> float:
        """Compute cosine similarity between two named movies."""
        idx_a = self.resolve_movie_index(title_a)
        idx_b = self.resolve_movie_index(title_b)
        sims = self._compute_similarities(idx_a)
        return float(np.clip(sims[idx_b], -1.0, 1.0))

    @abstractmethod
    def save(self, model_dir: str | Path) -> None:
        """Save model artifacts to disk."""

    @classmethod
    @abstractmethod
    def load(cls, model_dir: str | Path, movies_df: pd.DataFrame) -> "BaseRecommender":
        """Load model artifacts from disk."""

    @staticmethod
    def get_artifact_size_mb(model_dir: str | Path) -> float:
        """Calculate total disk footprint of saved model artifacts in MB."""
        p = Path(model_dir)
        if not p.exists():
            return 0.0
        total_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return round(total_bytes / (1024 * 1024), 4)
