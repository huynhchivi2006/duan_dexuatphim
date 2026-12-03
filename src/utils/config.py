"""Project-wide configuration loader and path resolver."""

from pathlib import Path
from typing import Any, Dict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve relative paths against PROJECT_ROOT."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Resolve path entries to absolute paths for consistency across scripts/notebooks/app
    resolved_paths = {}
    for key, rel_path in config.get("paths", {}).items():
        p = Path(rel_path)
        resolved_paths[key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    config["resolved_paths"] = resolved_paths
    config["project_root"] = str(PROJECT_ROOT)
    return config
