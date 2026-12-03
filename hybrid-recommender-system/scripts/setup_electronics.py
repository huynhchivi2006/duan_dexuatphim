"""Stream a compact, real Electronics subset from Amazon Reviews 2023 without downloading 7.4 GB."""

import json
from pathlib import Path
import re
import sys
import zlib
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommenders.collaborative import CollaborativeFilteringModel
from src.recommenders.content_models import DomainContentEngine
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("setup_electronics")

META_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Electronics.jsonl.gz"
REV_URL = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Electronics.jsonl.gz"


def _stream_jsonl_gz(url: str, max_lines: int):
    """Yield parsed JSON objects from a remote .jsonl.gz stream up to max_lines."""
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = ""
    count = 0
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf += dec.decompress(chunk).decode("utf-8", errors="ignore")
            lines = buf.split("\n")
            buf = lines.pop()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                    count += 1
                    if count >= max_lines:
                        return
                except json.JSONDecodeError:
                    continue


def _clean_prose(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text).lower())).strip()


def main() -> int:
    config = load_config()
    seed = config["project"]["random_state"]
    proc_dir = Path(config["resolved_paths"]["processed_dir"])
    models_dir = Path(config["resolved_paths"]["models_dir"])

    logger.info("Streaming first 15,000 Electronics metadata records...")
    meta_rows = []
    for obj in _stream_jsonl_gz(META_URL, max_lines=15000):
        asin = obj.get("parent_asin")
        title = str(obj.get("title") or "").strip()
        images = obj.get("images") or []
        img_url = ""
        if images and isinstance(images[0], dict):
            img_url = images[0].get("large") or images[0].get("thumb") or ""
        if not asin or not title or not img_url.startswith("http"):
            continue
        rating_num = int(obj.get("rating_number") or 0)
        if rating_num < 10:
            continue

        features = obj.get("features") or []
        desc = obj.get("description") or []
        details = obj.get("details") or {}
        store = str(obj.get("store") or details.get("Brand") or "Electronics").strip()
        cats = obj.get("categories") or []
        cats_str = ", ".join([str(c) for c in cats if c]) or "Electronics"
        full_desc = " ".join([str(x) for x in features if x] + [str(x) for x in desc if x]).strip()

        meta_rows.append({
            "item_id": asin,
            "title": title,
            "brand": store,
            "categories_str": cats_str,
            "average_rating": float(obj.get("average_rating") or 0.0),
            "rating_number": rating_num,
            "price": str(obj.get("price") or "N/A"),
            "description": full_desc[:600],
            "image_url": img_url,
            "bow_text": f"{_clean_prose(store)} {_clean_prose(title)} {_clean_prose(cats_str)} {_clean_prose(full_desc)}".strip(),
            "semantic_text": f"Product: {title}. Brand: {store}. Category: {cats_str}. Description: {full_desc[:450] or title}",
        })
        if len(meta_rows) >= 3000:
            break

    items_df = pd.DataFrame(meta_rows).drop_duplicates("item_id").reset_index(drop=True)
    target_asins = set(items_df["item_id"])
    logger.info("Collected %d Electronics products with images.", len(items_df))

    logger.info("Streaming Electronics reviews to match collected products...")
    rev_rows = []
    for obj in _stream_jsonl_gz(REV_URL, max_lines=120000):
        asin = obj.get("parent_asin") or obj.get("asin")
        uid = obj.get("user_id")
        rating = obj.get("rating")
        if uid and asin in target_asins and rating is not None:
            rev_rows.append((uid, asin, float(rating), int(obj.get("timestamp", 0))))

    rev_df = pd.DataFrame(rev_rows, columns=["user_id", "item_id", "rating", "timestamp"]).drop_duplicates(["user_id", "item_id"])
    logger.info("Collected %d matching Electronics reviews across %d users.", len(rev_df), rev_df["user_id"].nunique() if not rev_df.empty else 0)

    items_df.to_parquet(proc_dir / "electronics_items_clean.parquet", index=False)
    rev_df.to_parquet(proc_dir / "electronics_reviews_clean.parquet", index=False)

    logger.info("Training Electronics Content & CF models...")
    content_eng = DomainContentEngine(id_col="item_id", random_state=seed, svd_components=150, n_clusters=16).fit(items_df)
    cf_model = CollaborativeFilteringModel(item_id_col="item_id", n_factors=30, random_state=seed).fit(rev_df, items_df["item_id"].tolist())
    content_eng.save(models_dir / "electronics" / "content")
    cf_model.save(models_dir / "electronics" / "cf")
    logger.info("Electronics domain ready!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
