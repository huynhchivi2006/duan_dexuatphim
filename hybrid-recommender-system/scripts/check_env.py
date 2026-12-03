"""Environment verification script for Phase 1 (Windows + Python 3.11+)."""

import importlib
from pathlib import Path
import platform
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("check_env")

REQUIRED_PACKAGES = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("yaml", "pyyaml"),
    ("pyarrow", "pyarrow"),
    ("requests", "requests"),
    ("tqdm", "tqdm"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("sentence_transformers", "sentence-transformers"),
    ("torch", "torch"),
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
    ("pytest", "pytest"),
]


def check_python_version() -> bool:
    major, minor = sys.version_info[:2]
    ok = (major, minor) >= (3, 11)
    logger.info("OS: %s %s | Python: %s", platform.system(), platform.release(), sys.version.split()[0])
    if not ok:
        logger.error("Python 3.11+ is required, found %d.%d", major, minor)
    return ok


def check_packages() -> bool:
    all_ok = True
    for import_name, pkg_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "installed")
            logger.info("[OK] %-22s (%s)", pkg_name, ver)
        except Exception as exc:
            logger.error("[MISSING] %-22s: %s", pkg_name, exc)
            all_ok = False
    return all_ok


def check_directories(config: dict) -> bool:
    all_ok = True
    for key, path_str in config["resolved_paths"].items():
        p = Path(path_str)
        try:
            p.mkdir(parents=True, exist_ok=True)
            test_file = p / ".write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink()
            logger.info("[DIR OK] %s -> %s", key, p)
        except Exception as exc:
            logger.error("[DIR FAIL] %s (%s): %s", key, p, exc)
            all_ok = False
    return all_ok


def check_urls(config: dict) -> bool:
    import requests

    ds = config["datasets"]
    targets = [
        ("TMDB Movies", ds["tmdb"]["movies_url"]),
        ("TMDB Credits", ds["tmdb"]["credits_url"]),
        ("MovieLens Latest Small", ds["movielens"]["zip_url"]),
        ("Amazon All_Beauty Reviews", ds["amazon_all_beauty"]["reviews_url"]),
        ("Amazon All_Beauty Meta", ds["amazon_all_beauty"]["meta_url"]),
    ]
    all_ok = True
    for label, url in targets:
        try:
            resp = requests.head(url, allow_redirects=True, timeout=15)
            if resp.status_code == 200:
                size_mb = int(resp.headers.get("Content-Length", 0)) / (1024 * 1024)
                logger.info("[URL OK] %-26s (%.2f MB)", label, size_mb)
            else:
                logger.warning("[URL WARN] %-26s HTTP %s", label, resp.status_code)
                all_ok = False
        except Exception as exc:
            logger.error("[URL FAIL] %-26s: %s", label, exc)
            all_ok = False
    return all_ok


def main() -> int:
    logger.info("=== Phase 1 Environment Check ===")
    config = load_config()
    py_ok = check_python_version()
    pkg_ok = check_packages()
    dir_ok = check_directories(config)
    url_ok = check_urls(config)

    if py_ok and pkg_ok and dir_ok and url_ok:
        logger.info("Environment check PASSED. Ready to download datasets.")
        return 0
    logger.error("Environment check FAILED. Review errors above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
