"""Phase 3 tests for Content, Collaborative Filtering, and Hybrid recommenders."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommenders.collaborative import CollaborativeFilteringModel
from src.recommenders.content_models import DomainContentEngine
from src.recommenders.hybrid import HybridRecommender


def test_cf_and_hybrid_pipeline(tmp_path: Path):
    items = pd.DataFrame([
        {"item_id": 10, "bow_text": "scifi space", "semantic_text": "Space sci-fi adventure"},
        {"item_id": 20, "bow_text": "scifi mars", "semantic_text": "Astronaut survives on Mars"},
        {"item_id": 30, "bow_text": "romance drama", "semantic_text": "Romantic love story"},
        {"item_id": 40, "bow_text": "comedy family", "semantic_text": "Funny family animation"},
    ])
    ratings = pd.DataFrame([
        {"user_id": 1, "item_id": 10, "rating": 5.0},
        {"user_id": 1, "item_id": 20, "rating": 4.5},
        {"user_id": 2, "item_id": 10, "rating": 4.0},
        {"user_id": 2, "item_id": 30, "rating": 5.0},
        {"user_id": 3, "item_id": 30, "rating": 4.5},
        {"user_id": 3, "item_id": 40, "rating": 5.0},
    ])

    cf = CollaborativeFilteringModel(item_id_col="item_id", n_factors=2, random_state=42).fit(
        ratings, items["item_id"].tolist()
    )
    scores = cf.score_all_items_for_user(1)
    assert len(scores) == 4
    assert 0.0 <= float(scores.min()) <= float(scores.max()) <= 1.0 + 1e-5

    cf.save(tmp_path / "cf")
    cf_loaded = CollaborativeFilteringModel.load(tmp_path / "cf")
    assert np.allclose(scores, cf_loaded.score_all_items_for_user(1))

    # Minimal mock content engine using TF-IDF matrix directly for fast unit test
    eng = DomainContentEngine(id_col="item_id")
    eng.items_df = items
    eng.id_to_idx = {10: 0, 20: 1, 30: 2, 40: 3}
    from sklearn.feature_extraction.text import TfidfVectorizer
    eng.matrices["Sentence Embeddings"] = TfidfVectorizer().fit_transform(items["semantic_text"]).toarray().astype(np.float32)

    hybrid = HybridRecommender(eng, cf_loaded, content_method="Sentence Embeddings")
    rec_idx, rec_scores = hybrid.recommend_for_user(1, liked_item_indices=[0], seen_item_indices=[0], top_k=2)
    assert len(rec_idx) == 2
    assert 0 not in rec_idx
