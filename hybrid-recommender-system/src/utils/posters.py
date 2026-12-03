"""Real movie poster fetcher (Wikipedia Summary + Search API fallback) with disk cache."""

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
HEADERS = {"User-Agent": "CinemateLuxuryRecommender/1.0 (academic-project)"}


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
    """Luxury obsidian & gold fallback SVG poster."""
    safe_title = html.escape(str(title)[:38])
    safe_year = html.escape(str(year))
    safe_genre = html.escape(str(genre) or "CINEMA")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="400" height="260" viewBox="0 0 400 260">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="#1c202c"/><stop offset="100%" stop-color="#090b10"/>'
        f'</linearGradient></defs>'
        f'<rect width="400" height="260" rx="12" fill="url(#g)"/>'
        f'<rect x="12" y="12" width="376" height="236" rx="8" fill="none" stroke="#d4af37" stroke-opacity="0.35"/>'
        f'<text x="200" y="52" text-anchor="middle" fill="#d4af37" font-family="sans-serif" font-size="11" letter-spacing="2">{safe_genre.upper()}</text>'
        f'<text x="200" y="130" text-anchor="middle" fill="#f9fafb" font-family="Georgia, serif" font-size="20" font-weight="700">{safe_title}</text>'
        f'<text x="200" y="168" text-anchor="middle" fill="#9ca3af" font-family="sans-serif" font-size="13">{safe_year}</text>'
        f'</svg>'
    )
    return "data:image/svg+xml;utf8," + quote(svg)


def _fetch_wiki_summary_thumb(slug_title: str, require_film_kw: bool = False) -> str | None:
    slug = quote(slug_title.replace(" ", "_"), safe="()_'-:")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=4)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("type") == "disambiguation":
            return None
        if require_film_kw:
            blob = ((data.get("description") or "") + " " + (data.get("extract") or "")).lower()
            if "film" not in blob and "movie" not in blob:
                return None
        return data.get("thumbnail", {}).get("source")
    except Exception:
        return None


def _fetch_wikipedia_poster(title: str, year: str) -> str | None:
    clean_title = str(title).strip()
    clean_year = str(year).strip()

    # 1. Direct summary candidates
    candidates: List[Tuple[str, bool]] = []
    if clean_year and clean_year.isdigit():
        candidates.append((f"{clean_title} ({clean_year} film)", False))
    candidates.append((f"{clean_title} (film)", False))
    candidates.append((clean_title, True))

    for cand, req_kw in candidates:
        thumb = _fetch_wiki_summary_thumb(cand, require_film_kw=req_kw)
        if thumb:
            return thumb

    # 2. Fallback: Wikipedia Search API for exact film page
    try:
        q = f"{clean_title} {clean_year} film" if clean_year.isdigit() else f"{clean_title} film"
        sr = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": q, "srlimit": 2, "format": "json"},
            headers=HEADERS,
            timeout=4,
        )
        if sr.status_code == 200:
            hits = sr.json().get("query", {}).get("search", [])
            for hit in hits:
                thumb = _fetch_wiki_summary_thumb(hit["title"], require_film_kw=True)
                if thumb:
                    return thumb
    except Exception:
        pass
    return None


def get_posters_batch(movies: Iterable[Tuple[int, str, str, str]]) -> Dict[int, str]:
    """Fetch real movie poster URLs with persistent JSON cache."""
    movie_list = list(movies)
    cache = _load_cache()
    tmdb_key = os.getenv("TMDB_API_KEY", "").strip()

    missing = [m for m in movie_list if not cache.get(str(m[0]))]
    if missing:
        def _resolve(item: Tuple[int, str, str, str]) -> Tuple[str, str]:
            mid, title, year, _ = item
            url = None
            if tmdb_key:
                try:
                    r = requests.get(f"https://api.themoviedb.org/3/movie/{mid}", params={"api_key": tmdb_key}, timeout=4)
                    if r.status_code == 200 and r.json().get("poster_path"):
                        url = f"https://image.tmdb.org/t/p/w500{r.json()['poster_path']}"
                except Exception:
                    pass
            if not url:
                url = _fetch_wikipedia_poster(title, year)
            return str(mid), (url or "")

        with ThreadPoolExecutor(max_workers=8) as pool:
            for mid_str, found_url in pool.map(_resolve, missing):
                cache[mid_str] = found_url
        _save_cache(cache)

    return {
        int(mid): (cache[str(mid)] if cache.get(str(mid)) else make_fallback_poster_svg(title, year, genre))
        for mid, title, year, genre in movie_list
    }
