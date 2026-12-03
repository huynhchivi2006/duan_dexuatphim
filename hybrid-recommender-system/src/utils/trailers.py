"""YouTube movie trailer lookup with persistent disk caching."""

import json
from pathlib import Path
import re
from typing import Dict
from urllib.parse import quote_plus
import requests

from src.utils.config import PROJECT_ROOT

CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "trailer_cache.json"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
VIDEO_ID_RE = re.compile(r'"videoId"\s*:\s*"([a-zA-Z0-9_-]{11})"')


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


def get_trailer_url(movie_id: int, title: str, year: str = "") -> str | None:
    """Return a cached or freshly resolved YouTube trailer URL for a movie."""
    cache = _load_cache()
    key = str(movie_id)
    if key in cache:
        return cache[key] or None

    query = f"{title} {year} official trailer".strip()
    found_url = ""
    try:
        resp = requests.get(
            "https://www.youtube.com/results",
            params={"search_query": query},
            headers=HEADERS,
            timeout=6,
        )
        if resp.status_code == 200:
            matches = VIDEO_ID_RE.findall(resp.text)
            if matches:
                found_url = f"https://www.youtube.com/watch?v={matches[0]}"
    except Exception:
        found_url = ""

    cache[key] = found_url
    _save_cache(cache)
    return found_url or None


def get_youtube_search_fallback(title: str, year: str = "") -> str:
    q = quote_plus(f"{title} {year} official trailer".strip())
    return f"https://www.youtube.com/results?search_query={q}"
