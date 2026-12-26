"""Global pipeline configuration shared across all phases.

Single source of truth for switches that must stay consistent end-to-end
(e.g. whether non-first LiDAR returns are used at all). See ``pipeline.yaml``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_PIPELINE_CONFIG = Path(__file__).with_name("pipeline.yaml")


@lru_cache(maxsize=4)
def _load(config_path: str) -> dict:
    with Path(config_path).open() as f:
        return yaml.safe_load(f) or {}


def multi_return_enabled(config_path: Path | str | None = None) -> bool:
    """True if non-first LiDAR returns are used across the pipeline."""
    cfg = _load(str(config_path or DEFAULT_PIPELINE_CONFIG))
    return bool(cfg.get("multi_return", False))
