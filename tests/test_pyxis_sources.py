"""Behavior tests for the real-data source catalog and frozen candidates at the CLI seam."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def run_pyxis(*args, cwd=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [sys.executable, "-m", "pyxis", *[str(a) for a in args]],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_png(path, seed=0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, size=(32, 40, 3), dtype=np.uint8)).save(path)
    return path


def test_sources_catalog_lists_named_sources_and_frozen_candidates(tmp_path):
    output = tmp_path / "sources.json"
    result = run_pyxis("sources", "--output", output)

    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    sources = {item["id"]: item for item in payload["sources"]}
    assert {
        "uvdoc",
        "doc3d",
        "book100",
        "book3d",
        "docunet",
        "docreal",
        "sd7k",
        "rdd",
        "realdae",
        "reprint_textbook_pdf",
        "local_real_paired",
        "local_real_unpaired",
    } <= set(sources)
    for source_id in ("docunet", "docreal"):
        assert sources[source_id]["frozen_test_candidate"] is True
        assert sources[source_id]["trainable"] is False
        assert sources[source_id]["usage_policy"] == "frozen_test"
    assert set(payload["frozen_geometry_candidates"]) == {"docunet", "docreal"}
    for source_id in ("uvdoc", "doc3d", "book100", "book3d", "sd7k", "rdd", "realdae"):
        assert sources[source_id]["trainable"] is False
        assert sources[source_id]["license_status"] == "unclear"
    assert sources["reprint_textbook_pdf"]["kind"] == "pdf"
    assert sources["reprint_textbook_pdf"]["trainable"] is True
    for source in sources.values():
        assert source["source_url"]
        assert source["download_channel"]
        assert source["license"]
        assert source["terms"]


def _manifest_entry(tmp_path, source_id, *, usage=None):
    image = write_png(tmp_path / "images" / f"{source_id}.png", seed=1)
    entry = {
        "id": f"{source_id}-entry",
        "kind": "unpaired",
        "source_id": source_id,
        "source": "test fixture",
        "download_channel": "local fixture",
        "license": "CC0-1.0",
        "terms": "https://creativecommons.org/publicdomain/zero/1.0/",
        "license_status": "verified",
        "checksum": sha256(image),
        "group": f"{source_id}-group",
        "path": image.relative_to(tmp_path).as_posix(),
    }
    if usage is not None:
        entry["usage"] = usage
    manifest = tmp_path / f"manifest-{source_id}.json"
    manifest.write_text(
        json.dumps({"version": 1, "entries": [entry]}, indent=2), encoding="utf-8"
    )
    return manifest


def test_prepare_rejects_training_on_frozen_or_unverified_sources(tmp_path):
    frozen_manifest = _manifest_entry(tmp_path, "docunet")
    result = run_pyxis(
        "prepare",
        "--manifest",
        frozen_manifest,
        "--output",
        tmp_path / "prepared_frozen",
    )
    assert result.returncode != 0
    assert "frozen" in result.stderr.lower() or "train" in result.stderr.lower()

    unverified_manifest = _manifest_entry(tmp_path, "uvdoc")
    result = run_pyxis(
        "prepare",
        "--manifest",
        unverified_manifest,
        "--output",
        tmp_path / "prepared_unverified",
    )
    assert result.returncode != 0
    assert "trainable" in result.stderr.lower() or "verify" in result.stderr.lower()

    research_manifest = _manifest_entry(tmp_path, "docunet", usage="research_eval")
    result = run_pyxis(
        "prepare",
        "--manifest",
        research_manifest,
        "--output",
        tmp_path / "prepared_research",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(
        (tmp_path / "prepared_research" / "splits.json").read_text(encoding="utf-8")
    )
    assert [item["id"] for item in payload["research_eval"]] == ["docunet-entry"]
    assert all(not items for items in payload["splits"].values())
