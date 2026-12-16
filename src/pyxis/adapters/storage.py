"""Outer infrastructure: checksums and atomic artifact writing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


class FileChecksum:
    """Content digest service for data files and experiment artifacts."""

    @staticmethod
    def sha256(path) -> str:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()


class AtomicFileWriter:
    """Write text/JSON artifacts atomically so partial files never appear."""

    def write_text(self, path, text: str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)
        return target

    def write_json(
        self, path, payload: dict, *, ensure_ascii: bool = False, sort_keys: bool = True
    ) -> Path:
        text = (
            json.dumps(payload, indent=2, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
            + "\n"
        )
        return self.write_text(path, text)


class ImageFileWriter:
    """Write RGB uint8 page images as deterministic lossless PNG files."""

    def write_png(self, path, rgb: np.ndarray) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(
            target, format="PNG", compress_level=6
        )
        return target
