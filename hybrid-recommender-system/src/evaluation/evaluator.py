"""Temporal holdout evaluation comparing Content, Collaborative, and Hybrid recommenders."""

from typing import Any, Dict, List, Set, Tuple
import numpy as np
import pandas as pd

from src.recommenders.collaborative import CollaborativeFilteringModel
from src.recommenders.content_models import DomainContentEngine
from src.recommenders.hybrid import HybridRecommender


def temporal_user_split(
    ratings_df: pd.DataFrame,
    item_id_col: str,
    min_user_interactions: int = 5,
    holdout_n: int = 2,
    like_threshold: float = 3.5,
) -> Tuple[pd.DataFrame, Dict[Any, Set[Any]]]:
    """Hold out the last `holdout_n` liked items per eligible user for real evaluation."""
    df = ratings_df.sort_values(["user_id", "timestamp"]).copy()
    train_parts = []
    test_truth: Dict[Any, Set[Any]] = {}

    for uid, grp in df.groupby("user_id", sort=False):
        liked = grp[grp["rating"] >= like_threshold]
        if len(grp) >= min_user_interactions and len(liked) >= holdout_n + 1:
            test_rows = liked.tail(holdout_n)
            test_truth[uid] = set(test_rows[item_id_col].tolist())
            train_parts.append(grp.drop(index=test_rows.index))
        else:
            train_parts.append(grp)

    train_df = pd.concat(train_parts, ignore_index=True)
    return train_df, test_truth


def _metrics_at_k(rec_items: List[Any], truth: Set[Any], k: int) -> Tuple[float, float, float, float]:
    recs = rec_items[:k]
    hits = [1 if item in truth else 0 for item in recs]
    n_hits = sum(hits)
    precision = n_hits / k
    recall = n_hits / len(truth)
    hit_rate = 1.0 if n_hits > 0 else 0.0

    dcg = sum(h / np.log2(rank + 1) for rank, h in enumerate(hits, start=1))
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(len(truth), k) + 1))
    ndcg = float(dcg / idcg) if idcg > 0 else 0.0
    return precision, recall, hit_rate, ndcg


def evaluate_domain_models(
    items_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_truth: Dict[Any, Set[Any]],
    content_engine: DomainContentEngine,
    cf_model: CollaborativeFilteringModel,
    item_id_col: str,
    top_k: int = 10,
    max_eval_users: int = 200,
) -> pd.DataFrame:
    """Evaluate Content (TF-IDF), Semantic (Embeddings), Pure CF, and Hybrid on real holdout users."""
    id_to_idx = content_engine.id_to_idx
    idx_to_id = {idx: iid for iid, idx in id_to_idx.items()}

    # Precompute user history from train_df
    user_seen: Dict[Any, List[int]] = {}
    user_liked: Dict[Any, List[int]] = {}
    for uid, grp in train_df.groupby("user_id"):
        if uid not in test_truth:
            continue
        seen_idx = [id_to_idx[iid] for iid in grp[item_id_col] if iid in id_to_idx]
        liked_idx = [id_to_idx[iid] for iid in grp[grp["rating"] >= 3.5][item_id_col] if iid in id_to_idx]
        user_seen[uid] = seen_idx
        user_liked[uid] = liked_idx or seen_idx

    eval_users = list(test_truth.keys())[:max_eval_users]

    strategies = {
        "Content (TF-IDF)": HybridRecommender(content_engine, cf_model, cf_weight=0.0, content_weight=1.0, pop_weight=0.0, content_method="TF-IDF"),
        "Semantic (Embeddings)": HybridRecommender(content_engine, cf_model, cf_weight=0.0, content_weight=1.0, pop_weight=0.0, content_method="Sentence Embeddings"),
        "Collaborative (SVD CF)": HybridRecommender(content_engine, cf_model, cf_weight=1.0, content_weight=0.0, pop_weight=0.0),
        "Hybrid (CF + Semantic + Pop)": HybridRecommender(content_engine, cf_model, cf_weight=0.50, content_weight=0.40, pop_weight=0.10, content_method="Sentence Embeddings"),
    }

    rows = []
    for name, model in strategies.items():
        ps, rs, hrs, ndcgs = [], [], [], []
        for uid in eval_users:
            truth = test_truth[uid]
            rec_indices, _ = model.recommend_for_user(
                user_id=uid,
                liked_item_indices=user_liked.get(uid, []),
                seen_item_indices=user_seen.get(uid, []),
                top_k=top_k,
            )
            rec_ids = [idx_to_id[int(i)] for i in rec_indices]
            p, r, hr, ndcg = _metrics_at_k(rec_ids, truth, k=top_k)
            ps.append(p)
            rs.append(r)
            hrs.append(hr)
            ndcgs.append(ndcg)

        rows.append({
            "algorithm": name,
            "eval_users": len(eval_users),
            f"precision@{top_k}": round(float(np.mean(ps)), 4),
            f"recall@{top_k}": round(float(np.mean(rs)), 4),
            f"hit_rate@{top_k}": round(float(np.mean(hrs)), 4),
            f"ndcg@{top_k}": round(float(np.mean(ndcgs)), 4),
        })

    return pd.DataFrame(rows)
