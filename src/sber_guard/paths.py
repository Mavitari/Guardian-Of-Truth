from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Корень репозитория (родитель каталога `src`)."""
    return Path(__file__).resolve().parents[2]
