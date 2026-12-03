"""Collaborative Filtering (Matrix Factorization via TruncatedSVD on User-Item Ratings)."""

from pathlib import Path
import time
from typing import Any, Dict
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD


class CollaborativeFilteringModel:
    """SVD-based Collaborative Filtering model supporting MovieLens and Amazon interactions."""

    def __init__(self, item_id_col: str, n_factors: int = 50, random_state: int = 42) -> None:
        self.item_id_col = item_id_col
        self.n_factors = n_factors
        self.random_state = random_state

        self.user_to_idx: Dict[Any, int] = {}
        self.item_to_idx: Dict[Any, int] = {}
        self.idx_to_item: Dict[int, Any] = {}
        self.user_means: np.ndarray | None = None
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.item_popularity_prior: np.ndarray | None = None
        self.train_time_sec: float = 0.0

    def fit(self, ratings_df: pd.DataFrame, catalog_item_ids: list[Any]) -> "CollaborativeFilteringModel":
        t0 = time.perf_counter()
        self.item_to_idx = {iid: idx for idx, iid in enumerate(catalog_item_ids)}
        self.idx_to_item = {idx: iid for iid, idx in self.item_to_idx.items()}

        valid = ratings_df[ratings_df[self.item_id_col].isin(self.item_to_idx)].copy()
        unique_users = sorted(valid["user_id"].unique().tolist())
        self.user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}

        n_users = len(unique_users)
        n_items = len(catalog_item_ids)

        u_idx = valid["user_id"].map(self.user_to_idx).to_numpy()
        i_idx = valid[self.item_id_col].map(self.item_to_idx).to_numpy()
        vals = valid["rating"].to_numpy(dtype=np.float32)

        # User-mean centering so SVD captures relative preference deviations
        user_sum = np.zeros(n_users, dtype=np.float32)
        user_cnt = np.zeros(n_users, dtype=np.float32)
        np.add.at(user_sum, u_idx, vals)
        np.add.at(user_cnt, u_idx, 1.0)
        self.user_means = np.where(user_cnt > 0, user_sum / np.maximum(user_cnt, 1.0), 3.5)

        centered_vals = vals - self.user_means[u_idx]
        mat = sparse.csr_matrix((centered_vals, (u_idx, i_idx)), shape=(n_users, n_items), dtype=np.float32)

        eff_factors = min(self.n_factors, max(1, min(n_users, n_items) - 1))
        svd = TruncatedSVD(n_components=eff_factors, random_state=self.random_state)
        self.user_factors = svd.fit_transform(mat).astype(np.float32)
        self.item_factors = svd.components_.T.astype(np.float32)

        # Bayesian-smoothed popularity prior across all catalog items
        item_sum = np.zeros(n_items, dtype=np.float32)
        item_cnt = np.zeros(n_items, dtype=np.float32)
        np.add.at(item_sum, i_idx, vals)
        np.add.at(item_cnt, i_idx, 1.0)
        global_mean = float(vals.mean()) if len(vals) > 0 else 3.5
        bayesian = (item_sum + 10.0 * global_mean) / (item_cnt + 10.0)
        pop_boost = np.log1p(item_cnt)
        raw_prior = 0.6 * (bayesian / 5.0) + 0.4 * (pop_boost / max(float(pop_boost.max()), 1.0))
        self.item_popularity_prior = np.asarray(raw_prior, dtype=np.float32)

        self.train_time_sec = round(time.perf_counter() - t0, 3)
        return self

    def score_all_items_for_user(self, user_id: Any) -> np.ndarray:
        """Predict normalized CF scores in [0, 1] across all catalog items for a user."""
        if user_id not in self.user_to_idx:
            return self.item_popularity_prior.copy()

        uidx = self.user_to_idx[user_id]
        preds = self.user_means[uidx] + (self.item_factors @ self.user_factors[uidx])
        p_min, p_max = float(preds.min()), float(preds.max())
        if p_max - p_min > 1e-8:
            norm = (preds - p_min) / (p_max - p_min)
        else:
            norm = np.zeros_like(preds)
        return np.asarray(norm, dtype=np.float32)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "user_means.npy", self.user_means)
        np.save(out_dir / "user_factors.npy", self.user_factors)
        np.save(out_dir / "item_factors.npy", self.item_factors)
        np.save(out_dir / "item_popularity_prior.npy", self.item_popularity_prior)
        joblib.dump(
            {
                "item_id_col": self.item_id_col,
                "n_factors": self.n_factors,
                "random_state": self.random_state,
                "user_to_idx": self.user_to_idx,
                "item_to_idx": self.item_to_idx,
                "train_time_sec": self.train_time_sec,
            },
            out_dir / "cf_meta.joblib",
        )

    @classmethod
    def load(cls, in_dir: Path) -> "CollaborativeFilteringModel":
        meta = joblib.load(in_dir / "cf_meta.joblib")
        inst = cls(
            item_id_col=meta["item_id_col"],
            n_factors=meta["n_factors"],
            random_state=meta["random_state"],
        )
        inst.user_to_idx = meta["user_to_idx"]
        inst.item_to_idx = meta["item_to_idx"]
        inst.idx_to_item = {idx: iid for iid, idx in inst.item_to_idx.items()}
        inst.user_means = np.load(in_dir / "user_means.npy")
        inst.user_factors = np.load(in_dir / "user_factors.npy")
        inst.item_factors = np.load(in_dir / "item_factors.npy")
        inst.item_popularity_prior = np.load(in_dir / "item_popularity_prior.npy")
        inst.train_time_sec = meta["train_time_sec"]
        return inst
