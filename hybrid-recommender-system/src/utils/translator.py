"""Concurrent EN -> VI overview translator with persistent JSON cache."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple
import requests

from src.utils.config import PROJECT_ROOT

CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "vi_overview_cache.json"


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


def _translate_one(text: str) -> str:
    clean = str(text or "").strip()
    if not clean:
        return ""
    try:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "vi", "dt": "t", "q": clean[:450]},
            timeout=5,
        )
        if resp.status_code == 200:
            data = resp.json()
            return "".join(seg[0] for seg in data[0] if seg and seg[0])
    except Exception:
        pass
    return clean


def translate_overviews_batch(items: Iterable[Tuple[int, str]]) -> Dict[int, str]:
    """Translate (movie_id, english_overview) pairs to Vietnamese using disk cache."""
    item_list = list(items)
    cache = _load_cache()
    missing = [(mid, text) for mid, text in item_list if str(mid) not in cache]

    if missing:
        def _worker(pair: Tuple[int, str]) -> Tuple[str, str]:
            mid, txt = pair
            return str(mid), _translate_one(txt)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for mid_str, vi_txt in pool.map(_worker, missing):
                if vi_txt:
                    cache[mid_str] = vi_txt
        _save_cache(cache)

    return {int(mid): cache.get(str(mid), txt) for mid, txt in item_list}
