"""Built-in configuration defaults and TOML config loading."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path

DEFAULT_CONFIG = {
    "pdf": {
        "min_dpi": 150.0,
        "min_page_coverage": 0.5,
    },
}


def _deep_merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def load_config(path=None):
    """Return the built-in defaults merged with the TOML file at `path`, if any."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with Path(path).open("rb") as fh:
            user_config = tomllib.load(fh)
        _deep_merge(config, user_config)
    return config
