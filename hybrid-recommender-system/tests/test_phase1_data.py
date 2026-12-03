"""Phase 1 unit tests for configuration, Windows path resolution, and dataset validation."""

from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config


def test_config_and_amazon_scope():
    cfg = load_config()
    assert cfg["project"]["phase"] == 1
    assert cfg["datasets"]["amazon_all_beauty"]["category"] == "All_Beauty"
    assert "All_Beauty.jsonl.gz" in cfg["datasets"]["amazon_all_beauty"]["reviews_url"]
    assert "meta_All_Beauty.jsonl.gz" in cfg["datasets"]["amazon_all_beauty"]["meta_url"]


def test_resolved_paths_exist():
    cfg = load_config()
    for key in ["tmdb_dir", "movielens_dir", "amazon_dir", "processed_dir", "models_dir"]:
        assert Path(cfg["resolved_paths"][key]).exists()
