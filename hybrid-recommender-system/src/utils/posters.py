"""Real movie poster fetcher using batched Wikipedia PageImages API + disk cache (avoids 429 rate limits)."""

import html
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from urllib.parse import quote
import requests

from src.utils.config import PROJECT_ROOT

CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "poster_cache.json"
HEADERS = {"User-Agent": "CinemateLuxuryRecommender/2.0 (https://github.com/huynhchivi2006/duan_dexuatphim)"}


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
        f'<svg xmlns="http://www.w3.org/2000/svg" width="400" height="600" viewBox="0 0 400 600">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="#1c202c"/><stop offset="100%" stop-color="#090b10"/>'
        f'</linearGradient></defs>'
        f'<rect width="400" height="600" rx="12" fill="url(#g)"/>'
        f'<rect x="14" y="14" width="372" height="572" rx="8" fill="none" stroke="#d4af37" stroke-opacity="0.35"/>'
        f'<text x="200" y="75" text-anchor="middle" fill="#d4af37" font-family="sans-serif" font-size="13" letter-spacing="2">{safe_genre.upper()}</text>'
        f'<text x="200" y="290" text-anchor="middle" fill="#f9fafb" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700">{safe_title}</text>'
        f'<text x="200" y="335" text-anchor="middle" fill="#9ca3af" font-family="sans-serif" font-size="15">{safe_year}</text>'
        f'</svg>'
    )
    return "data:image/svg+xml;utf8," + quote(svg)


BAD_URL_SUBSTRINGS = (
    "flag_of_", "clapperboard", ".svg", "press_conference", ".webm", "lyhung",
    "ng%c3%b4_thanh_v%c3%a2n", "do%c3%a3n_qu%e1%bb%91c", "thu_qu%e1%bb%b3nh",
    "son_tung", "l%c3%aa_h%e1%ba%a1_anh", "miu_l%c3%aa", "l%e1%bb%87_quy%c3%aan",
    "lan_ng%e1%bb%8dc", "haniff_closing", "zoneintrest", "official_trailer",
    "gage_skidmore", "comic_con", "red_carpet", "tiff.jpg", "nycc_",
)


def _is_valid_poster_url(url: str) -> bool:
    low = str(url or "").lower()
    if not low.startswith("http"):
        return False
    if any(b in low for b in BAD_URL_SUBSTRINGS):
        return False
    # Wikimedia Commons almost exclusively hosts actor portraits / event photos / objects;
    # real theatrical posters live on /wikipedia/en/ or /wikipedia/vi/ unless filename explicitly says 'poster'.
    if "/wikipedia/commons/" in low or "/commons/thumb/" in low:
        fname = low.split("?")[0].rsplit("/", 1)[-1]
        if "poster" not in fname:
            return False
    return True


def _is_film_page(title: str, extract: str) -> bool:
    t_low = (title or "").lower()
    if any(tag in t_low for tag in ("(film)", " film)", "(phim)", " phim)")):
        return True
    e_low = (extract or "").lower()[:260]
    person_kws = ("actor", "actress", "singer", "diễn viên", "ca sĩ", "nhạc sĩ", "politician", "footballer")
    if any(pk in e_low for pk in person_kws) and ("is a " in e_low or "was a " in e_low or "là một " in e_low):
        return False
    return any(fk in e_low for fk in ("film", "movie", "phim", "anime", "directed by", "đạo diễn"))


def _batch_wiki_pageimages(titles_list: List[str], host: str = "en.wikipedia.org") -> Dict[str, str]:
    """Fetch verified film poster thumbnails for up to 40 Wikipedia titles in ONE HTTP request."""
    found: Dict[str, str] = {}
    if not titles_list:
        return found
    for i in range(0, len(titles_list), 40):
        chunk = titles_list[i : i + 40]
        try:
            resp = requests.get(
                f"https://{host}/w/api.php",
                params={
                    "action": "query",
                    "prop": "pageimages|extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 220,
                    "piprop": "thumbnail",
                    "pithumbsize": 500,
                    "pilicense": "any",
                    "redirects": 1,
                    "titles": "|".join(chunk),
                    "format": "json",
                },
                headers=HEADERS,
                timeout=10,
            )
            if resp.status_code != 200:
                continue
            data = resp.json().get("query", {})
            norm_map = {n["to"]: n["from"] for n in data.get("normalized", [])}
            redir_map = {r["to"]: norm_map.get(r["from"], r["from"]) for r in data.get("redirects", [])}
            for page in data.get("pages", {}).values():
                tinfo = page.get("thumbnail") or {}
                thumb = (tinfo.get("source") or "").split("?")[0]
                w, h = int(tinfo.get("width", 0)), int(tinfo.get("height", 0))
                if not _is_valid_poster_url(thumb):
                    continue
                if w > 0 and h > 0 and w > h * 1.15:
                    continue
                ptitle = page.get("title", "")
                if not _is_film_page(ptitle, page.get("extract") or ""):
                    continue
                orig = redir_map.get(ptitle, norm_map.get(ptitle, ptitle))
                found[orig] = thumb
                found[ptitle] = thumb
        except Exception:
            continue
    return found


def _search_single_wiki_poster(title: str, year: str) -> str | None:
    """Gentle exact-film-only search fallback (rejects actor biographies, Commons photos, flags, and SVGs)."""
    for host, q in [
        ("en.wikipedia.org", f"{title} ({year} film)" if year.isdigit() else f"{title} (film)"),
        ("vi.wikipedia.org", f"{title} (phim)"),
        ("vi.wikipedia.org", f"{title} (phim {year})" if year.isdigit() else title),
    ]:
        try:
            resp = requests.get(
                f"https://{host}/w/api.php",
                params={
                    "action": "query",
                    "prop": "pageimages|extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 220,
                    "piprop": "thumbnail",
                    "pithumbsize": 500,
                    "pilicense": "any",
                    "redirects": 1,
                    "titles": q,
                    "format": "json",
                },
                headers=HEADERS,
                timeout=5,
            )
            if resp.status_code != 200:
                continue
            for page in resp.json().get("query", {}).get("pages", {}).values():
                tinfo = page.get("thumbnail") or {}
                thumb = (tinfo.get("source") or "").split("?")[0]
                w, h = int(tinfo.get("width", 0)), int(tinfo.get("height", 0))
                if not _is_valid_poster_url(thumb):
                    continue
                if w > 0 and h > 0 and w > h * 1.15:
                    continue
                if _is_film_page(page.get("title", ""), page.get("extract") or ""):
                    return thumb
        except Exception:
            continue
    return None


def get_posters_batch(movies: Iterable[Tuple[int, str, str, str]]) -> Dict[int, str]:
    """Fetch real movie poster URLs via batched Wikipedia PageImages API + persistent cache."""
    movie_list = list(movies)
    cache = _load_cache()
    tmdb_key = os.getenv("TMDB_API_KEY", "").strip()

    missing = [m for m in movie_list if not _is_valid_poster_url(cache.get(str(m[0]), ""))]
    if missing:
        # 1. Optional TMDB key lookup
        if tmdb_key:
            still_missing = []
            for mid, title, year, genre in missing:
                try:
                    r = requests.get(f"https://api.themoviedb.org/3/movie/{mid}", params={"api_key": tmdb_key}, timeout=4)
                    if r.status_code == 200 and r.json().get("poster_path"):
                        cache[str(mid)] = f"https://image.tmdb.org/t/p/w500{r.json()['poster_path']}"
                        continue
                except Exception:
                    pass
                still_missing.append((mid, title, year, genre))
            missing = still_missing

        # 2. Batched Wikipedia PageImages lookup (1-3 HTTP calls for all missing!)
        if missing:
            cand_titles: List[str] = []
            item_cands: Dict[int, List[str]] = {}
            for mid, title, year, _ in missing:
                c = []
                if str(year).strip().isdigit():
                    c.append(f"{title} ({year} film)")
                c.append(f"{title} (film)")
                c.append(str(title).strip())
                item_cands[int(mid)] = c
                cand_titles.extend(c)

            thumbs_en = _batch_wiki_pageimages(list(dict.fromkeys(cand_titles)), host="en.wikipedia.org")
            still_miss_items = []
            for mid, title, year, genre in missing:
                matched = None
                for c in item_cands[int(mid)]:
                    if c in thumbs_en:
                        matched = thumbs_en[c]
                        break
                if matched:
                    cache[str(mid)] = matched
                else:
                    still_miss_items.append((mid, title, year, genre))

            # 3. Gentle search fallback only for remaining items (never cache empty on 429)
            for mid, title, year, _ in still_miss_items[:12]:
                found = _search_single_wiki_poster(str(title), str(year))
                if found:
                    cache[str(mid)] = found

        _save_cache(cache)

    return {
        int(mid): (cache[str(mid)] if _is_valid_poster_url(cache.get(str(mid), "")) else make_fallback_poster_svg(title, year, genre))
        for mid, title, year, genre in movie_list
    }
