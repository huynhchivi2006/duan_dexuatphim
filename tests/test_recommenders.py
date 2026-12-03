"""Unit tests for all 5 recommenders, error handling, and save/load persistence."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.recommenders import (
    CountRecommender,
    EmbeddingRecommender,
    KMeansRecommender,
    MovieNotFoundError,
    SvdRecommender,
    TfidfRecommender,
)


def _toy_movies_df() -> pd.DataFrame:
    data = [
        (1, "Space Odyssey", ["Sci-Fi", "Adventure"], "sci-fi space astronauts moon artificial intelligence", "A journey into space with AI.", "2001", 8.3, 5000),
        (2, "Interstellar", ["Sci-Fi", "Drama"], "sci-fi space wormhole black hole astronauts", "Astronauts travel through a wormhole in space.", "2014", 8.5, 12000),
        (3, "The Martian", ["Sci-Fi", "Adventure"], "sci-fi mars astronaut survival space", "An astronaut survives alone on Mars.", "2015", 8.0, 9000),
        (4, "The Notebook", ["Romance", "Drama"], "romance love letter memory elderly", "A young couple falls in love in the 1940s.", "2004", 7.9, 6000),
        (5, "Pride and Prejudice", ["Romance", "Drama"], "romance period drama marriage family", "Sparks fly when spirited Elizabeth meets Darcy.", "2005", 7.8, 4500),
        (6, "Toy Story", ["Animation", "Comedy"], "animation toys friendship woody buzz", "A cowboy doll is jealous of a new spaceman toy.", "1995", 8.3, 8000),
    ]
    rows = []
    for mid, title, genres, bow, overview, year, avg, cnt in data:
        rows.append({
            "movie_id": mid,
            "title": title,
            "genres_list": genres,
            "genres_str": ", ".join(genres),
            "primary_genre": genres[0],
            "overview": overview,
            "keywords_list": bow.split()[:3],
            "keywords_str": ", ".join(bow.split()[:3]),
            "cast_list": ["Actor A"],
            "cast_str": "Actor A",
            "director": "Director X",
            "vote_average": avg,
            "vote_count": cnt,
            "release_date": f"{year}-01-01",
            "release_year": year,
            "bow_text": bow,
            "semantic_text": f"Title: {title}. Genres: {', '.join(genres)}. Overview: {overview}",
        })
    return pd.DataFrame(rows)


def test_classical_recommenders_and_persistence(tmp_path: Path):
    df = _toy_movies_df()

    for cls, kwargs in [
        (CountRecommender, {"max_features": 500, "ngram_range": (1, 1)}),
        (TfidfRecommender, {"max_features": 500, "ngram_range": (1, 1)}),
        (SvdRecommender, {"n_components": 4, "max_features": 500, "ngram_range": (1, 1), "random_state": 42}),
    ]:
        model = cls(**kwargs).fit(df)
        recs = model.recommend("Space Odyssey", top_k=3)
        assert len(recs) == 3
        assert "Space Odyssey" not in recs["title"].tolist()
        assert recs["similarity_score"].is_monotonic_decreasing

        save_dir = tmp_path / cls.__name__
        model.save(save_dir)
        loaded = cls.load(save_dir, df)
        recs_loaded = loaded.recommend("space odyssey", top_k=3)  # Case-insensitive check
        assert recs["title"].tolist() == recs_loaded["title"].tolist()


def test_modern_recommenders_with_embeddings(tmp_path: Path):
    df = _toy_movies_df()
    # Deterministic synthetic unit vectors simulating 384-d embeddings (3 Sci-Fi, 2 Romance, 1 Animation)
    rng = np.random.default_rng(42)
    emb = rng.normal(size=(len(df), 16)).astype(np.float32)
    emb[0:3, 0] += 5.0
    emb[3:5, 1] += 5.0
    emb[5, 2] += 5.0

    emb_model = EmbeddingRecommender().fit(df, precomputed_embeddings=emb)
    recs_e = emb_model.recommend("Space Odyssey", top_k=2)
    assert set(recs_e["title"]).issubset({"Interstellar", "The Martian"})

    km_model = KMeansRecommender(n_clusters=3, random_state=42).fit(df, precomputed_embeddings=emb)
    recs_k = km_model.recommend("Space Odyssey", top_k=2)
    assert len(recs_k) == 2
    assert "cluster_id" in recs_k.columns

    km_dir = tmp_path / "kmeans"
    km_model.save(km_dir)
    loaded_km = KMeansRecommender.load(km_dir, df)
    assert loaded_km.recommend("Space Odyssey", top_k=2)["title"].tolist() == recs_k["title"].tolist()


def test_missing_movie_raises_error_with_suggestions():
    df = _toy_movies_df()
    model = CountRecommender(max_features=500, ngram_range=(1, 1)).fit(df)
    with pytest.raises(MovieNotFoundError) as exc_info:
        model.recommend("Interstelar", top_k=3)
    assert "Interstellar" in str(exc_info.value)


def test_recommend_for_profile():
    df = _toy_movies_df()
    model = TfidfRecommender(max_features=500, ngram_range=(1, 1)).fit(df)
    recs = model.recommend_for_profile(["Space Odyssey", "Interstellar"], top_k=2)
    assert len(recs) == 2
    assert "Space Odyssey" not in recs["title"].tolist()
    assert "Interstellar" not in recs["title"].tolist()
    assert recs.iloc[0]["title"] == "The Martian"
