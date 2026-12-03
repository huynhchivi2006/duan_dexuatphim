"""Unit tests for evaluation metrics."""

from src.evaluation.metrics import (
    f1_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_ranking_metrics():
    relevant = {1, 3, 5, 7}
    recommended = [1, 2, 3, 4, 5]

    p = precision_at_k(recommended, relevant, k=5)
    r = recall_at_k(recommended, relevant, k=5)
    f1 = f1_at_k(p, r)
    ndcg = ndcg_at_k(recommended, relevant, k=5)

    assert abs(p - 0.6) < 1e-6
    assert abs(r - 0.75) < 1e-6
    assert abs(f1 - (2 * 0.6 * 0.75 / 1.35)) < 1e-6
    assert 0.0 < ndcg <= 1.0
