"""Recommendation and clustering evaluation metrics computed on real dataset ground truth."""

from typing import Dict, List, Sequence, Set
import numpy as np
import pandas as pd


def build_relevance_sets(
    movies_df: pd.DataFrame,
    query_indices: Sequence[int],
    min_genre_jaccard: float = 0.35,
) -> Dict[int, Set[int]]:
    """Build content-based proxy ground truth sets using genres + keywords Jaccard overlap.

    A candidate movie j is relevant to query movie i (j != i) if:
    - They share at least one genre, AND
    - Jaccard similarity over (genres U keywords) >= min_genre_jaccard,
      OR Jaccard similarity over genres alone >= 0.60 with at least 1 shared keyword/director.
    """
    genre_sets: List[Set[str]] = [set(g) for g in movies_df["genres_list"]]
    kw_sets: List[Set[str]] = [set(k) for k in movies_df["keywords_list"]]
    directors: List[str] = movies_df["director"].fillna("").tolist()

    relevance: Dict[int, Set[int]] = {}
    n = len(movies_df)

    for q_idx in query_indices:
        qg = genre_sets[q_idx]
        qk = kw_sets[q_idx]
        qd = directors[q_idx]
        q_meta = qg | qk

        rel = set()
        for j in range(n):
            if j == q_idx:
                continue
            jg = genre_sets[j]
            if not qg or not jg:
                continue
            shared_g = len(qg & jg)
            if shared_g == 0:
                continue

            genre_jacc = shared_g / len(qg | jg)
            j_meta = jg | kw_sets[j]
            meta_jacc = len(q_meta & j_meta) / len(q_meta | j_meta) if (q_meta | j_meta) else 0.0
            same_dir = bool(qd and qd == directors[j])

            if meta_jacc >= min_genre_jaccard or (genre_jacc >= 0.60 and (len(qk & kw_sets[j]) >= 1 or same_dir)):
                rel.add(j)

        # Fallback: if a movie has very rare keywords, use strict genre Jaccard >= 0.5
        if not rel and qg:
            for j in range(n):
                if j != q_idx and genre_sets[j]:
                    g_jacc = len(qg & genre_sets[j]) / len(qg | genre_sets[j])
                    if g_jacc >= 0.5:
                        rel.add(j)

        relevance[int(q_idx)] = rel

    return relevance


def precision_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    recs = list(recommended)[:k]
    if not recs:
        return 0.0
    hits = sum(1 for item in recs if item in relevant)
    return hits / len(recs)


def recall_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    recs = list(recommended)[:k]
    hits = sum(1 for item in recs if item in relevant)
    return hits / len(relevant)


def f1_at_k(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def ndcg_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    recs = list(recommended)[:k]
    if not recs or not relevant:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recs, start=1):
        if item in relevant:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(relevant), len(recs))
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def intra_list_diversity(recommended: Sequence[int], movies_df: pd.DataFrame) -> float:
    """Compute model-agnostic Intra-list Diversity (1 - avg pairwise genre+keyword Jaccard similarity)."""
    recs = list(recommended)
    if len(recs) < 2:
        return 0.0

    meta_sets = [
        set(movies_df.iloc[idx]["genres_list"]) | set(movies_df.iloc[idx]["keywords_list"])
        for idx in recs
    ]
    dists = []
    for i in range(len(meta_sets)):
        for j in range(i + 1, len(meta_sets)):
            union = meta_sets[i] | meta_sets[j]
            if not union:
                dists.append(1.0)
            else:
                jacc = len(meta_sets[i] & meta_sets[j]) / len(union)
                dists.append(1.0 - jacc)
    return float(np.mean(dists)) if dists else 0.0
