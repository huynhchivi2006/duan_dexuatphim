"""Recommender system implementations (Classical & Modern)."""

from src.recommenders.base import BaseRecommender, MovieNotFoundError
from src.recommenders.count_recommender import CountRecommender
from src.recommenders.tfidf_recommender import TfidfRecommender
from src.recommenders.svd_recommender import SvdRecommender
from src.recommenders.embedding_recommender import EmbeddingRecommender
from src.recommenders.kmeans_recommender import KMeansRecommender

__all__ = [
    "BaseRecommender",
    "MovieNotFoundError",
    "CountRecommender",
    "TfidfRecommender",
    "SvdRecommender",
    "EmbeddingRecommender",
    "KMeansRecommender",
]
