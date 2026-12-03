"""Unit tests for data preprocessing and dual text representation."""

import pandas as pd
from src.preprocessing.cleaner import preprocess_movies
from src.utils.config import load_config


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "movie_id": 1,
            "title": "Inception",
            "genres": '[{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}]',
            "overview": "A thief who steals corporate secrets through dream-sharing technology.",
            "keywords": '[{"id": 1, "name": "dream"}, {"id": 2, "name": "subconscious"}]',
            "cast": '[{"name": "Leonardo DiCaprio"}, {"name": "Joseph Gordon-Levitt"}]',
            "crew": '[{"job": "Director", "name": "Christopher Nolan"}]',
            "vote_average": 8.1,
            "vote_count": 14000,
            "release_date": "2010-07-15",
        },
        {
            "movie_id": 1,  # Duplicate movie_id should be deduplicated
            "title": "Inception",
            "genres": '[{"id": 28, "name": "Action"}]',
            "overview": "Duplicate entry with lower votes.",
            "keywords": "[]",
            "cast": "[]",
            "crew": "[]",
            "vote_average": 8.0,
            "vote_count": 100,
            "release_date": "2010-07-15",
        },
        {
            "movie_id": 2,
            "title": "Short",
            "genres": "[]",
            "overview": "Too short",  # Below min_overview_length=10 -> filtered out
            "keywords": "[]",
            "cast": "[]",
            "crew": "[]",
            "vote_average": 5.0,
            "vote_count": 10,
            "release_date": None,
        },
    ])


def test_preprocess_movies_dedup_and_fields():
    cfg = load_config()
    clean = preprocess_movies(_sample_raw_df(), cfg)

    assert len(clean) == 1
    row = clean.iloc[0]
    assert row["title"] == "Inception"
    assert row["director"] == "Christopher Nolan"
    assert "Action" in row["genres_list"]
    assert "christophernolan" in row["bow_text"]
    assert "Director: Christopher Nolan." in row["semantic_text"]
    assert row["release_year"] == "2010"
