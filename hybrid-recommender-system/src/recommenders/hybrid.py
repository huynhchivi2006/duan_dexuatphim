"""Hybrid Recommender combining Collaborative Filtering, Semantic Content, and Popularity Prior."""

from typing import Any, List, Tuple
import numpy as np

from src.recommenders.collaborative import CollaborativeFilteringModel
from src.recommenders.content_models import DomainContentEngine


class HybridRecommender:
    """Weighted + Switching Hybrid Recommender."""

    def __init__(
        self,
        content_engine: DomainContentEngine,
        cf_model: CollaborativeFilteringModel,
        cf_weight: float = 0.50,
        content_weight: float = 0.40,
        pop_weight: float = 0.10,
        content_method: str = "Sentence Embeddings",
    ) -> None:
        self.content_engine = content_engine
        self.cf_model = cf_model
        self.cf_weight = cf_weight
        self.content_weight = content_weight
        self.pop_weight = pop_weight
        self.content_method = content_method

    def recommend_for_user(
        self,
        user_id: Any,
        liked_item_indices: List[int],
        seen_item_indices: List[int],
        top_k: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute hybrid personalized scores for a user, excluding seen items."""
        cf_scores = self.cf_model.score_all_items_for_user(user_id)
        pop_scores = self.cf_model.item_popularity_prior

        if liked_item_indices:
            content_scores = self.content_engine.similarity_vector_for_profile(
                liked_item_indices, method=self.content_method
            )
            c_min, c_max = float(content_scores.min()), float(content_scores.max())
            if c_max - c_min > 1e-8:
                content_scores = (content_scores - c_min) / (c_max - c_min)
        else:
            content_scores = np.zeros_like(cf_scores)

        # Switching: if cold-start user (not in CF), rely on content + popularity
        if user_id not in self.cf_model.user_to_idx:
            if liked_item_indices:
                final_scores = 0.80 * content_scores + 0.20 * pop_scores
            else:
                final_scores = pop_scores.copy()
        else:
            final_scores = (
                self.cf_weight * cf_scores
                + self.content_weight * content_scores
                + self.pop_weight * pop_scores
            )

        if seen_item_indices:
            final_scores[seen_item_indices] = -np.inf

        k = min(top_k, len(final_scores) - len(set(seen_item_indices)))
        if k <= 0:
            return np.array([], dtype=int), np.array([], dtype=np.float32)

        top_idx = np.argpartition(final_scores, -k)[-k:]
        top_idx = top_idx[np.argsort(final_scores[top_idx])[::-1]]
        return top_idx, final_scores[top_idx]
