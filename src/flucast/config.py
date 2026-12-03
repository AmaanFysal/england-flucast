"""Load config.toml from the repository root."""

from __future__ import annotations

import tomllib
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.toml"


@cache
def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def repo_path(relative: str) -> Path:
    """Resolve a path from the config against the repository root."""
    return ROOT / relative
