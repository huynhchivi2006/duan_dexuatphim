"""Movie poster fetcher with disk caching, concurrent batching, and SVG fallback."""

from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from urllib.parse import quote
import requests

from src.utils.config import PROJECT_ROOT

CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "poster_cache.json"
HEADERS = {"User-Agent": "IntelligentMovieRecommender/1.0 (academic-project)"}

GENRE_PALETTE = {
    "Action": ("#b91c1c", "#1f2937"),
    "Adventure": ("#0369a1", "#0f172a"),
    "Animation": ("#7c3aed", "#1e1b4b"),
    "Comedy": ("#d97706", "#1f2937"),
    "Crime": ("#374151", "#111827"),
    "Drama": ("#1d4ed8", "#0f172a"),
    "Fantasy": ("#6d28d9", "#1e1b4b"),
    "Horror": ("#7f1d1d", "#09090b"),
    "Romance": ("#be185d", "#1f2937"),
    "Science Fiction": ("#0f766e", "#0f172a"),
    "Thriller": ("#4338ca", "#09090b"),
}


def _load_cache() -> Dict[str, str]:
    if CACHE_PATH.exists():
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_cache(cache: Dict[str, str]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def make_fallback_poster_svg(title: str, year: str = "", genre: str = "") -> str:
    """Generate a crisp inline SVG data URI poster when no external image is available."""
    c1, c2 = GENRE_PALETTE.get(genre, ("#1e3a8a", "#0f172a"))
    safe_title = html.escape(str(title)[:42])
    safe_year = html.escape(str(year))
    safe_genre = html.escape(str(genre) or "Movie")

    # Split title into up to 3 lines for clean poster typography
    words = safe_title.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= 16:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    lines = lines[:3]

    tspans = "".join(
        f'<tspan x="150" dy="{0 if i == 0 else 30}">{line}</tspan>'
        for i, line in enumerate(lines)
    )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450" viewBox="0 0 300 450">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{c1}"/><stop offset="100%" stop-color="{c2}"/>'
        f'</linearGradient></defs>'
        f'<rect width="300" height="450" rx="14" fill="url(#g)"/>'
        f'<rect x="16" y="16" width="268" height="418" rx="10" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="1.5"/>'
        f'<text x="150" y="65" text-anchor="middle" fill="rgba(255,255,255,0.75)" font-family="sans-serif" font-size="14" font-weight="600">{safe_genre.upper()}</text>'
        f'<text x="150" y="210" text-anchor="middle" fill="#ffffff" font-family="sans-serif" font-size="22" font-weight="700">{tspans}</text>'
        f'<text x="150" y="395" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-family="sans-serif" font-size="16">{safe_year}</text>'
        f'</svg>'
    )
    return "data:image/svg+xml;utf8," + quote(svg)


def _fetch_tmdb_poster(movie_id: int, api_key: str) -> str | None:
    try:
        resp = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            params={"api_key": api_key},
            timeout=4,
        )
        if resp.status_code == 200:
            path = resp.json().get("poster_path")
            if path:
                return f"https://image.tmdb.org/t/p/w500{path}"
    except Exception:
        pass
    return None


def _fetch_wikipedia_poster(title: str, year: str) -> str | None:
    clean_title = str(title).strip()
    clean_year = str(year).strip()
    candidates = []
    if clean_year and clean_year.isdigit():
        candidates.append(f"{clean_title} ({clean_year} film)")
    candidates.append(f"{clean_title} (film)")
    candidates.append(clean_title)

    for cand in candidates:
        slug = quote(cand.replace(" ", "_"), safe="()_'-:")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=4)
            if resp.status_code != 200:
                continue
            data = resp.json()
            if data.get("type") == "disambiguation":
                continue
            desc = (data.get("description") or "").lower()
            extract = (data.get("extract") or "").lower()
            # Ensure plain title matches an actual film article
            if cand == clean_title and "film" not in desc and "film" not in extract and "movie" not in extract:
                continue
            thumb = data.get("thumbnail", {}).get("source")
            if thumb:
                return thumb
        except Exception:
            continue
    return None


def get_posters_batch(movies: Iterable[Tuple[int, str, str, str]]) -> Dict[int, str]:
    """Fetch poster URLs for a list of (movie_id, title, release_year, primary_genre) tuples."""
    movie_list = list(movies)
    cache = _load_cache()
    tmdb_key = os.getenv("TMDB_API_KEY", "").strip()

    missing = [m for m in movie_list if str(m[0]) not in cache]
    if missing:
        def _resolve(item: Tuple[int, str, str, str]) -> Tuple[str, str]:
            mid, title, year, _ = item
            url = _fetch_tmdb_poster(mid, tmdb_key) if tmdb_key else None
            if not url:
                url = _fetch_wikipedia_poster(title, year)
            return str(mid), (url or "")

        with ThreadPoolExecutor(max_workers=8) as pool:
            for mid_str, found_url in pool.map(_resolve, missing):
                cache[mid_str] = found_url
        _save_cache(cache)

    result: Dict[int, str] = {}
    for mid, title, year, genre in movie_list:
        cached = cache.get(str(mid), "")
        result[int(mid)] = cached if cached else make_fallback_poster_svg(title, year, genre)
    return result
