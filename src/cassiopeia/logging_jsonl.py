"""Per-page JSONL log writer."""

from __future__ import annotations

import json
from pathlib import Path


def write_jsonl(path, records):
    path = Path(path)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
