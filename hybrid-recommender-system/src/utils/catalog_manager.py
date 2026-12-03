"""Admin CRUD manager for Movies and Electronics Products with synchronized model matrices."""

from pathlib import Path
import re
import time
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.utils.config import load_config


def _clean_prose(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text).lower())).strip()


def _domain_paths(domain: str) -> tuple[Path, Path]:
    cfg = load_config()
    pdir = Path(cfg["resolved_paths"]["processed_dir"])
    mdir = Path(cfg["resolved_paths"]["models_dir"]) / domain
    if domain == "movies":
        return pdir / "tmdb_movies_clean.parquet", mdir
    return pdir / "electronics_items_clean.parquet", mdir


def _append_zero_or_encoded_row(mdir: Path, semantic_text: str) -> None:
    """Keep saved numpy/npz matrices row-aligned when adding a new catalog item."""
    if not mdir.exists():
        return

    # Encode 1 item with SentenceTransformer if possible; fallback to mean vector
    emb_path = mdir / "emb_matrix.npy"
    if emb_path.exists():
        emb_mat = np.load(emb_path)
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
            vec = model.encode([semantic_text], show_progress_bar=False, normalize_embeddings=True)
            new_emb = np.asarray(vec, dtype=np.float32)
        except Exception:
            mean_v = emb_mat.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(mean_v)
            new_emb = (mean_v / norm if norm > 0 else mean_v).astype(np.float32)
        np.save(emb_path, np.vstack([emb_mat, new_emb]))

    for fname in ["svd_matrix.npy", "coords_2d.npy"]:
        fpath = mdir / fname
        if fpath.exists():
            arr = np.load(fpath)
            pad = np.zeros((1, arr.shape[1]), dtype=arr.dtype)
            np.save(fpath, np.vstack([arr, pad]))

    km_path = mdir / "kmeans_labels.npy"
    if km_path.exists():
        lbls = np.load(km_path)
        np.save(km_path, np.append(lbls, lbls[0] if len(lbls) else 0))

    for sp_name in ["count_matrix.npz", "tfidf_matrix.npz"]:
        sp_path = mdir / sp_name
        if sp_path.exists():
            mat = sparse.load_npz(sp_path)
            zero_row = sparse.csr_matrix((1, mat.shape[1]), dtype=mat.dtype)
            sparse.save_npz(sp_path, sparse.vstack([mat, zero_row], format="csr"))


def _delete_matrix_row(mdir: Path, row_idx: int) -> None:
    """Remove row_idx from all saved numpy/npz matrices to keep index alignment exact."""
    if not mdir.exists():
        return

    for fname in ["emb_matrix.npy", "svd_matrix.npy", "coords_2d.npy", "kmeans_labels.npy"]:
        fpath = mdir / fname
        if fpath.exists():
            arr = np.load(fpath)
            if 0 <= row_idx < len(arr):
                np.save(fpath, np.delete(arr, row_idx, axis=0))

    for sp_name in ["count_matrix.npz", "tfidf_matrix.npz"]:
        sp_path = mdir / sp_name
        if sp_path.exists():
            mat = sparse.load_npz(sp_path)
            if 0 <= row_idx < mat.shape[0]:
                keep = np.ones(mat.shape[0], dtype=bool)
                keep[row_idx] = False
                sparse.save_npz(sp_path, mat[keep])


def add_movie(
    title: str,
    genres: List[str],
    overview: str,
    director: str,
    cast_str: str,
    keywords_str: str,
    release_year: str,
    vote_average: float,
    poster_url: str = "",
) -> int:
    parquet_path, mdir = _domain_paths("movies")
    df = pd.read_parquet(parquet_path)
    new_id = int(df["movie_id"].max()) + 1 if not df.empty else 1

    genres_clean = [g.strip() for g in genres if g.strip()] or ["Drama"]
    genres_str = ", ".join(genres_clean)
    bow_text = f"{_clean_prose(genres_str)} {_clean_prose(director)} {_clean_prose(cast_str)} {_clean_prose(overview)}".strip()
    semantic_text = (
        f"Title: {title}. Genres: {genres_str}. Overview: {overview} "
        f"Keywords: {keywords_str}. Cast: {cast_str}. Director: {director}."
    )

    new_row = {
        "movie_id": new_id,
        "title": title.strip(),
        "genres_list": genres_clean,
        "genres_str": genres_str,
        "primary_genre": genres_clean[0],
        "overview": overview.strip(),
        "keywords_list": [k.strip() for k in keywords_str.split(",") if k.strip()],
        "keywords_str": keywords_str.strip(),
        "cast_list": [c.strip() for c in cast_str.split(",") if c.strip()],
        "cast_str": cast_str.strip(),
        "director": director.strip(),
        "vote_average": float(vote_average),
        "vote_count": 100,
        "release_date": f"{release_year.strip()}-01-01",
        "release_year": release_year.strip(),
        "bow_text": bow_text,
        "semantic_text": semantic_text,
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_parquet(parquet_path, index=False)
    _append_zero_or_encoded_row(mdir / "content", semantic_text)

    if poster_url.strip():
        from src.utils.posters import _load_cache, _save_cache
        cache = _load_cache()
        cache[str(new_id)] = poster_url.strip()
        _save_cache(cache)

    return new_id


def update_movie(
    movie_id: int,
    title: str,
    genres: List[str],
    overview: str,
    director: str,
    cast_str: str,
    release_year: str,
    vote_average: float,
) -> bool:
    parquet_path, _ = _domain_paths("movies")
    df = pd.read_parquet(parquet_path)
    mask = df["movie_id"] == int(movie_id)
    if not mask.any():
        return False

    idx = df.index[mask][0]
    genres_clean = [g.strip() for g in genres if g.strip()] or ["Drama"]
    genres_str = ", ".join(genres_clean)
    df.at[idx, "title"] = title.strip()
    df.at[idx, "genres_list"] = genres_clean
    df.at[idx, "genres_str"] = genres_str
    df.at[idx, "primary_genre"] = genres_clean[0]
    df.at[idx, "overview"] = overview.strip()
    df.at[idx, "director"] = director.strip()
    df.at[idx, "cast_str"] = cast_str.strip()
    df.at[idx, "cast_list"] = [c.strip() for c in cast_str.split(",") if c.strip()]
    df.at[idx, "release_year"] = release_year.strip()
    df.at[idx, "vote_average"] = float(vote_average)
    df.to_parquet(parquet_path, index=False)
    return True


def delete_movie(movie_id: int) -> bool:
    parquet_path, mdir = _domain_paths("movies")
    df = pd.read_parquet(parquet_path)
    matches = df.index[df["movie_id"] == int(movie_id)].tolist()
    if not matches:
        return False
    row_idx = int(matches[0])
    df = df.drop(index=row_idx).reset_index(drop=True)
    df.to_parquet(parquet_path, index=False)
    _delete_matrix_row(mdir / "content", row_idx)
    return True


def add_product(
    title: str,
    brand: str,
    categories_str: str,
    price: str,
    average_rating: float,
    description: str,
    image_url: str,
) -> str:
    parquet_path, mdir = _domain_paths("electronics")
    df = pd.read_parquet(parquet_path)
    new_id = f"CUSTOM_{int(time.time() * 1000)}"
    bow_text = f"{_clean_prose(brand)} {_clean_prose(title)} {_clean_prose(categories_str)} {_clean_prose(description)}".strip()
    semantic_text = f"Product: {title}. Brand: {brand}. Category: {categories_str}. Description: {description[:450] or title}"

    new_row = {
        "item_id": new_id,
        "title": title.strip(),
        "brand": brand.strip(),
        "categories_str": categories_str.strip() or "Electronics",
        "average_rating": float(average_rating),
        "rating_number": 50,
        "price": price.strip() or "N/A",
        "description": description.strip(),
        "image_url": image_url.strip(),
        "bow_text": bow_text,
        "semantic_text": semantic_text,
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_parquet(parquet_path, index=False)
    _append_zero_or_encoded_row(mdir / "content", semantic_text)
    return new_id


def update_product(
    item_id: str,
    title: str,
    brand: str,
    price: str,
    average_rating: float,
    description: str,
    image_url: str,
) -> bool:
    parquet_path, _ = _domain_paths("electronics")
    df = pd.read_parquet(parquet_path)
    mask = df["item_id"] == str(item_id)
    if not mask.any():
        return False
    idx = df.index[mask][0]
    df.at[idx, "title"] = title.strip()
    df.at[idx, "brand"] = brand.strip()
    df.at[idx, "price"] = price.strip()
    df.at[idx, "average_rating"] = float(average_rating)
    df.at[idx, "description"] = description.strip()
    df.at[idx, "image_url"] = image_url.strip()
    df.to_parquet(parquet_path, index=False)
    return True


def delete_product(item_id: str) -> bool:
    parquet_path, mdir = _domain_paths("electronics")
    df = pd.read_parquet(parquet_path)
    matches = df.index[df["item_id"] == str(item_id)].tolist()
    if not matches:
        return False
    row_idx = int(matches[0])
    df = df.drop(index=row_idx).reset_index(drop=True)
    df.to_parquet(parquet_path, index=False)
    _delete_matrix_row(mdir / "content", row_idx)
    return True
