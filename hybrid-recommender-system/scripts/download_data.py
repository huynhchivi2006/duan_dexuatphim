"""CLI entrypoint to download and validate Phase 1 datasets."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.downloader import download_all_datasets
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("download_data")


def main() -> int:
    try:
        config = load_config()
        logger.info("Starting Phase 1 dataset download & validation...")
        summaries = download_all_datasets(config)
        print("\n=== Phase 1 Dataset Validation Summary ===")
        print(json.dumps(summaries, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        logger.exception("Phase 1 dataset pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
