"""Enrich tmdb_movies_clean.parquet with notable 2011-2026 movies across VN, KR, CN, JP/Anime, IN, and US/EU."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple
from urllib.parse import quote, unquote
import numpy as np
import pandas as pd
import requests
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.posters import _load_cache as load_poster_cache, _save_cache as save_poster_cache

logger = get_logger("enrich_recent_movies")
HEADERS = {"User-Agent": "CinemateCatalogEnricher/1.0 (academic-project)"}

GENRE_MAP = {
    "action": "Action",
    "adventure": "Adventure",
    "animation": "Animation",
    "anime": "Animation",
    "comedy": "Comedy",
    "crime": "Crime",
    "documentary": "Documentary",
    "drama": "Drama",
    "family": "Family",
    "fantasy": "Fantasy",
    "horror": "Horror",
    "mystery": "Mystery",
    "romance": "Romance",
    "romantic": "Romance",
    "science fiction": "Science Fiction",
    "sci-fi": "Science Fiction",
    "thriller": "Thriller",
    "war": "War",
    "history": "History",
    "music": "Music",
}


def _map_genres(raw_genres: str, is_anime: bool = False) -> List[str]:
    found = []
    low = str(raw_genres or "").lower()
    for kw, mapped in GENRE_MAP.items():
        if kw in low and mapped not in found:
            found.append(mapped)
    if is_anime and "Animation" not in found:
        found.insert(0, "Animation")
    return found or ["Drama"]


def _clean_prose(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text).lower())).strip()


def fetch_wikidata_region(
    country_qids: List[str],
    lang_code: str,
    year_min: int,
    year_max: int,
    limit: int,
    min_sitelinks: int = 3,
    wiki_host: str = "en.wikipedia.org",
) -> List[Dict[str, Any]]:
    values_str = " ".join(f"wd:{q}" for q in country_qids)
    query = f"""
    SELECT ?film ?title (MIN(?y) AS ?year)
           (GROUP_CONCAT(DISTINCT ?dirLabel; separator=", ") AS ?directors)
           (GROUP_CONCAT(DISTINCT ?castLabel; separator=", ") AS ?casts)
           (GROUP_CONCAT(DISTINCT ?gLabel; separator=", ") AS ?genres)
           (SAMPLE(?wikiUrl) AS ?wiki) (SAMPLE(?sl) AS ?sitelinks)
    WHERE {{
      VALUES ?country {{ {values_str} }}
      ?film wdt:P31 wd:Q11424; wdt:P495 ?country; wdt:P577 ?date; wikibase:sitelinks ?sl.
      FILTER(?sl >= {min_sitelinks})
      BIND(YEAR(?date) AS ?y)
      FILTER(?y >= {year_min} && ?y <= {year_max})
      ?wikiUrl schema:about ?film; schema:isPartOf <https://{wiki_host}/>.
      ?film rdfs:label ?title. FILTER(LANG(?title) = "{'vi' if wiki_host.startswith('vi') else 'en'}")
      OPTIONAL {{ ?film wdt:P57 ?dir. ?dir rdfs:label ?dirLabel. FILTER(LANG(?dirLabel) = "en") }}
      OPTIONAL {{ ?film wdt:P161 ?cast. ?cast rdfs:label ?castLabel. FILTER(LANG(?castLabel) = "en") }}
      OPTIONAL {{ ?film wdt:P136 ?g. ?g rdfs:label ?gLabel. FILTER(LANG(?gLabel) = "en") }}
    }}
    GROUP BY ?film ?title
    ORDER BY DESC(?sitelinks) DESC(?year)
    LIMIT {limit}
    """
    try:
        resp = requests.get(
            "https://query.wikidata.org/sparql",
            params={"query": query, "format": "json"},
            headers=HEADERS,
            timeout=35,
        )
        resp.raise_for_status()
        bindings = resp.json().get("results", {}).get("bindings", [])
    except Exception as exc:
        logger.warning("Wikidata query failed for %s (%s): %s", lang_code, country_qids, exc)
        return []

    results = []
    for b in bindings:
        title = b.get("title", {}).get("value", "").strip()
        wiki_url = b.get("wiki", {}).get("value", "")
        year = b.get("year", {}).get("value", "2020")
        if not title or not wiki_url:
            continue
        results.append({
            "title": title,
            "year": str(year)[:4],
            "directors": b.get("directors", {}).get("value", ""),
            "casts": ", ".join([c.strip() for c in b.get("casts", {}).get("value", "").split(",") if c.strip()][:5]),
            "raw_genres": b.get("genres", {}).get("value", ""),
            "wiki_url": wiki_url,
            "wiki_host": wiki_host,
            "original_language": lang_code,
            "sitelinks": int(b.get("sitelinks", {}).get("value", 5)),
        })
    logger.info("Fetched %d candidates for lang=%s (%d-%d)", len(results), lang_code, year_min, year_max)
    return results


def _fetch_wiki_details(item: Dict[str, Any]) -> Dict[str, Any]:
    wiki_url = item["wiki_url"]
    slug = wiki_url.split("/wiki/")[-1]
    host = item["wiki_host"]
    api_url = f"https://{host}/api/rest_v1/page/summary/{slug}"
    overview = ""
    thumb = ""
    try:
        r = requests.get(api_url, headers=HEADERS, timeout=6)
        if r.status_code == 200:
            data = r.json()
            overview = (data.get("extract") or "").strip()
            thumb = (data.get("thumbnail") or {}).get("source", "")
    except Exception:
        pass
    item["overview"] = overview or f"{item['title']} ({item['year']}) - {item['raw_genres']}."
    item["poster_url"] = thumb
    return item


def main() -> int:
    config = load_config()
    proc_dir = Path(config["resolved_paths"]["processed_dir"])
    mdir = Path(config["resolved_paths"]["models_dir"]) / "movies" / "content"
    parquet_path = proc_dir / "tmdb_movies_clean.parquet"

    df = pd.read_parquet(parquet_path)
    existing_titles = set(df["title"].astype(str).str.strip().str.lower())

    # Fetch notable films from last ~15 years (2011 - 2026) across all regions
    batches = [
        fetch_wikidata_region(["Q881"], "vi", 2011, 2026, limit=45, min_sitelinks=1, wiki_host="vi.wikipedia.org"),
        fetch_wikidata_region(["Q884"], "ko", 2011, 2026, limit=90, min_sitelinks=3, wiki_host="en.wikipedia.org"),
        fetch_wikidata_region(["Q148", "Q8646"], "zh", 2011, 2026, limit=90, min_sitelinks=3, wiki_host="en.wikipedia.org"),
        fetch_wikidata_region(["Q17"], "ja", 2011, 2026, limit=95, min_sitelinks=4, wiki_host="en.wikipedia.org"),
        fetch_wikidata_region(["Q668"], "hi", 2014, 2026, limit=60, min_sitelinks=10, wiki_host="en.wikipedia.org"),
        fetch_wikidata_region(["Q30"], "en", 2018, 2026, limit=120, min_sitelinks=28, wiki_host="en.wikipedia.org"),
    ]

    candidates: List[Dict[str, Any]] = []
    seen_new = set()
    for batch in batches:
        for item in batch:
            t_low = item["title"].lower()
            if t_low in existing_titles or t_low in seen_new:
                continue
            seen_new.add(t_low)
            candidates.append(item)

    logger.info("Total unique new movies to enrich with Wikipedia summaries/posters: %d", len(candidates))
    if not candidates:
        logger.info("No new movies to add.")
        return 0

    with ThreadPoolExecutor(max_workers=12) as pool:
        enriched = list(pool.map(_fetch_wiki_details, candidates))

    max_id = int(df["movie_id"].max())
    poster_cache = load_poster_cache()
    new_rows = []
    new_sem_texts = []

    for offset, item in enumerate(enriched, start=1):
        new_id = max_id + offset
        is_anime = item["original_language"] == "ja" and "anim" in item["raw_genres"].lower()
        genres_list = _map_genres(item["raw_genres"], is_anime=is_anime)
        genres_str = ", ".join(genres_list)
        director = item["directors"].split(",")[0].strip() if item["directors"] else ""
        cast_str = item["casts"]
        kw_list = [k.strip() for k in item["raw_genres"].split(",") if k.strip()][:6]
        if is_anime and "anime" not in [k.lower() for k in kw_list]:
            kw_list.append("anime")
        kw_str = ", ".join(kw_list)
        overview = item["overview"][:600]

        bow_text = f"{_clean_prose(genres_str)} {_clean_prose(director)} {_clean_prose(cast_str)} {_clean_prose(overview)}".strip()
        sem_text = f"Title: {item['title']}. Genres: {genres_str}. Overview: {overview} Keywords: {kw_str}. Cast: {cast_str}. Director: {director}."

        # Estimate realistic TMDB-like popularity/rating from Wikipedia sitelinks
        sl = item["sitelinks"]
        est_votes = min(15000, max(120, sl * 85))
        est_rating = round(min(8.6, 6.4 + min(sl, 50) * 0.035), 1)

        new_rows.append({
            "movie_id": new_id,
            "title": item["title"],
            "genres_list": genres_list,
            "genres_str": genres_str,
            "primary_genre": genres_list[0],
            "overview": overview,
            "keywords_list": kw_list,
            "keywords_str": kw_str,
            "cast_list": [c.strip() for c in cast_str.split(",") if c.strip()],
            "cast_str": cast_str,
            "director": director,
            "vote_average": est_rating,
            "vote_count": est_votes,
            "release_date": f"{item['year']}-01-01",
            "release_year": item["year"],
            "bow_text": bow_text,
            "semantic_text": sem_text,
            "original_language": item["original_language"],
        })
        new_sem_texts.append(sem_text)
        if item["poster_url"]:
            poster_cache[str(new_id)] = item["poster_url"]

    save_poster_cache(poster_cache)

    new_df = pd.DataFrame(new_rows)
    combined_df = pd.concat([df, new_df], ignore_index=True)
    combined_df.to_parquet(parquet_path, index=False)
    logger.info("Updated catalog: %d -> %d movies", len(df), len(combined_df))

    # Batch encode new movies with all-MiniLM-L6-v2 and align saved matrices
    if mdir.exists():
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer("all-MiniLM-L6-v2")
        new_emb = np.asarray(
            st_model.encode(new_sem_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True),
            dtype=np.float32,
        )
        emb_mat = np.load(mdir / "emb_matrix.npy")
        np.save(mdir / "emb_matrix.npy", np.vstack([emb_mat, new_emb]))

        n_add = len(new_rows)
        for fname in ["svd_matrix.npy", "coords_2d.npy"]:
            arr = np.load(mdir / fname)
            np.save(mdir / fname, np.vstack([arr, np.zeros((n_add, arr.shape[1]), dtype=arr.dtype)]))

        lbls = np.load(mdir / "kmeans_labels.npy")
        np.save(mdir / "kmeans_labels.npy", np.concatenate([lbls, np.zeros(n_add, dtype=lbls.dtype)]))

        for sp_name in ["count_matrix.npz", "tfidf_matrix.npz"]:
            mat = sparse.load_npz(mdir / sp_name)
            sparse.save_npz(mdir / sp_name, sparse.vstack([mat, sparse.csr_matrix((n_add, mat.shape[1]), dtype=mat.dtype)], format="csr"))
        logger.info("Aligned all saved model matrices to %d rows.", len(combined_df))

    return 0


if __name__ == "__main__":
    sys.exit(main())
