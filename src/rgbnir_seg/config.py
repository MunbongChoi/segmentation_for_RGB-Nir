from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a path relative to base_dir when it is not absolute."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if base_dir is None:
        base_dir = Path.cwd()
    return Path(base_dir).resolve() / candidate
