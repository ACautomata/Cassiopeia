"""Behavior tests for `pyxis prepare` and dataset intake at the env seam."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pdf_helpers import add_raster_page, save_pdf
from pyxis.env import PyxisEnv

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


def write_png(path, seed=0, size=(32, 40)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(img).save(path)
    return path


def _base_entry(tmp_path, entry_id, group, kind="paired", seed=0):
    image = write_png(tmp_path / "images" / f"{entry_id}.png", seed=seed)
    entry = {
        "id": entry_id,
        "kind": kind,
        "source": "Pyxis test fixture (synthetic page)",
        "download_channel": "local fixture",
        "license": "CC0-1.0",
        "terms": "https://creativecommons.org/publicdomain/zero/1.0/",
        "license_status": "verified",
        "checksum": sha256(image),
        "group": group,
        "path": str(image.relative_to(tmp_path)),
    }
    if kind == "paired":
        reference = write_png(tmp_path / "refs" / f"{entry_id}.png", seed=seed + 1000)
        entry["reference_path"] = str(reference.relative_to(tmp_path))
        entry["reference_checksum"] = sha256(reference)
    return entry


def write_manifest(tmp_path, entries):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"version": 1, "entries": entries}, indent=2), encoding="utf-8"
    )
    return manifest


def prepare(tmp_path, entries, output_name="prepared"):
    manifest = write_manifest(tmp_path, entries)
    output = tmp_path / output_name
    result = run_pyxis("prepare", "--manifest", manifest, "--output", output)
    return result, output


# ---------------------------------------------------------------------------
# Slice 1: manifest validation and licensing gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_field",
    [
        "source",
        "download_channel",
        "license",
        "terms",
        "license_status",
        "checksum",
        "group",
        "kind",
    ],
)
def test_prepare_rejects_manifest_entry_missing_required_field(tmp_path, missing_field):
    entry = _base_entry(tmp_path, "e1", "group-a")
    del entry[missing_field]

    result, output = prepare(tmp_path, [entry])

    assert result.returncode != 0
    assert missing_field in result.stderr.lower()
    assert not (output / "splits.json").exists()


def _pdf_entry(tmp_path, entry_id, group, seed=0, pages=2):
    pdf = tmp_path / "pdfs" / f"{entry_id}.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    images = [
        rng.integers(0, 256, size=(40, 32, 3), dtype=np.uint8) for _ in range(pages)
    ]
    save_pdf(pdf, lambda doc: [add_raster_page(doc, img) for img in images])
    return {
        "id": entry_id,
        "kind": "pdf",
        "source": "Pyxis test fixture (synthetic scanned PDF)",
        "download_channel": "local fixture",
        "license": "CC0-1.0",
        "terms": "https://creativecommons.org/publicdomain/zero/1.0/",
        "license_status": "verified",
        "checksum": sha256(pdf),
        "group": group,
        "path": str(pdf.relative_to(tmp_path)),
    }


# ---------------------------------------------------------------------------
# Slice 2: valid manifest -> deterministic group splits, checksum verification
# ---------------------------------------------------------------------------


def test_prepare_writes_deterministic_group_splits_for_all_entry_kinds(tmp_path):
    entries = [
        _base_entry(tmp_path, "paired-1", "doc-a", kind="paired", seed=1),
        _base_entry(tmp_path, "paired-2", "doc-a", kind="paired", seed=2),
        _base_entry(tmp_path, "unpaired-1", "doc-b", kind="unpaired", seed=3),
        _base_entry(tmp_path, "unpaired-2", "doc-b", kind="unpaired", seed=4),
        _pdf_entry(tmp_path, "pdf-1", "doc-c", seed=5),
    ]

    result, output = prepare(tmp_path, entries, "prepared-a")
    assert result.returncode == 0, result.stderr

    splits_path = output / "splits.json"
    assert splits_path.is_file()
    payload = json.loads(splits_path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    splits = payload["splits"]
    assert set(splits) == {"train", "val", "test"}

    assigned = {}
    for split_name, items in splits.items():
        for item in items:
            assert item["id"] not in assigned
            assigned[item["id"]] = split_name
    assert set(assigned) == {
        "paired-1",
        "paired-2",
        "unpaired-1",
        "unpaired-2",
        "pdf-1",
    }
    assert assigned["paired-1"] == assigned["paired-2"]
    assert assigned["unpaired-1"] == assigned["unpaired-2"]

    # Re-running with reversed manifest order yields byte-identical splits.
    result_b, output_b = prepare(tmp_path, list(reversed(entries)), "prepared-b")
    assert result_b.returncode == 0, result_b.stderr
    assert (output_b / "splits.json").read_bytes() == splits_path.read_bytes()


def test_prepare_rejects_checksum_mismatch(tmp_path):
    entry = _base_entry(tmp_path, "e1", "group-a")
    (tmp_path / entry["path"]).write_bytes(b"tampered")

    result, output = prepare(tmp_path, [entry])

    assert result.returncode != 0
    assert "checksum" in result.stderr.lower()
    assert not (output / "splits.json").exists()


def test_prepare_rejects_unpaired_entry_carrying_reference(tmp_path):
    entry = _base_entry(tmp_path, "u1", "group-a", kind="unpaired")
    entry["reference_path"] = entry["path"]
    entry["reference_checksum"] = entry["checksum"]

    result, output = prepare(tmp_path, [entry])

    assert result.returncode != 0
    assert "reference" in result.stderr.lower()


# ---------------------------------------------------------------------------
# Slice 3: licensing gate, gated data, explicit split conflicts, output guard
# ---------------------------------------------------------------------------


def test_prepare_rejects_unclear_license_marked_trainable(tmp_path):
    entry = _base_entry(tmp_path, "e1", "group-a")
    entry["license_status"] = "unclear"

    result, output = prepare(tmp_path, [entry])

    assert result.returncode != 0
    assert "unclear" in result.stderr.lower()
    assert not (output / "splits.json").exists()


def test_prepare_keeps_unclear_license_research_eval_out_of_trainable_splits(tmp_path):
    entry = _base_entry(tmp_path, "e1", "group-a")
    entry["license_status"] = "unclear"
    entry["license"] = "unknown (third-party repost)"
    entry["usage"] = "research_eval"

    result, output = prepare(tmp_path, [entry])

    assert result.returncode == 0, result.stderr
    payload = json.loads((output / "splits.json").read_text(encoding="utf-8"))
    trainable_ids = {
        item["id"]
        for items in payload["splits"].values()
        for item in items
    }
    assert "e1" not in trainable_ids
    assert [item["id"] for item in payload["research_eval"]] == ["e1"]


def test_prepare_does_not_download_or_split_gated_unconfirmed_entry(tmp_path):
    entry = _base_entry(tmp_path, "gated-1", "group-gated")
    entry["license_status"] = "gated"
    entry["path"] = "remote/not-downloaded.png"
    del entry["checksum"]
    entry["checksum"] = "0" * 64

    result, output = prepare(tmp_path, [entry])

    assert result.returncode == 0, result.stderr
    payload = json.loads((output / "splits.json").read_text(encoding="utf-8"))
    trainable_ids = {
        item["id"]
        for items in payload["splits"].values()
        for item in items
    }
    assert "gated-1" not in trainable_ids
    assert [item["id"] for item in payload["pending_confirmation"]] == ["gated-1"]
    assert not (tmp_path / "remote" / "not-downloaded.png").exists()


def test_prepare_rejects_group_assigned_to_multiple_splits(tmp_path):
    first = _base_entry(tmp_path, "e1", "same-group", seed=1)
    second = _base_entry(tmp_path, "e2", "same-group", seed=2)
    first["split"] = "train"
    second["split"] = "test"

    result, output = prepare(tmp_path, [first, second])

    assert result.returncode != 0
    assert "same-group" in result.stderr
    assert not (output / "splits.json").exists()


def test_prepare_refuses_output_inside_git_repo_without_ignore(tmp_path):
    entry = _base_entry(tmp_path, "e1", "group-a")
    manifest = write_manifest(tmp_path, [entry])
    output = REPO_ROOT / "pyxis-unignored-output-should-not-exist"
    try:
        result = run_pyxis("prepare", "--manifest", manifest, "--output", output)
        assert result.returncode != 0
        assert "git" in result.stderr.lower()
        assert not output.exists()
    finally:
        if output.exists():
            shutil.rmtree(output)


# ---------------------------------------------------------------------------
# Slice 4: frozen real paired test set
# ---------------------------------------------------------------------------


def _frozen_test_payload(output):
    return json.loads((output / "frozen_test.json").read_text(encoding="utf-8"))


def test_prepare_freezes_paired_test_entries_and_keeps_them_out_of_train_val(tmp_path):
    paired_test = _base_entry(tmp_path, "paired-test", "doc-test", kind="paired", seed=1)
    paired_test["split"] = "test"
    unpaired_test = _base_entry(tmp_path, "unpaired-test", "doc-test-u", kind="unpaired", seed=2)
    unpaired_test["split"] = "test"
    train_entry = _base_entry(tmp_path, "train-1", "doc-train", kind="paired", seed=3)
    train_entry["split"] = "train"

    result, output = prepare(tmp_path, [paired_test, unpaired_test, train_entry])
    assert result.returncode == 0, result.stderr

    frozen = _frozen_test_payload(output)
    assert frozen["version"] == 1
    assert [item["id"] for item in frozen["entries"]] == ["paired-test"]
    assert frozen["entries"][0]["group"] == "doc-test"
    assert frozen["entries"][0]["checksum"] == paired_test["checksum"]
    assert frozen["entries"][0]["reference_checksum"] == paired_test["reference_checksum"]

    payload = json.loads((output / "splits.json").read_text(encoding="utf-8"))
    train_val_ids = {
        item["id"]
        for name in ("train", "val")
        for item in payload["splits"][name]
    }
    assert "paired-test" not in train_val_ids
    assert "unpaired-test" not in train_val_ids
    assert "train-1" in train_val_ids

    # Re-running the same manifest leaves the frozen set byte-identical.
    frozen_bytes = (output / "frozen_test.json").read_bytes()
    result_again, _ = prepare(tmp_path, [paired_test, unpaired_test, train_entry])
    assert result_again.returncode == 0, result_again.stderr
    assert (output / "frozen_test.json").read_bytes() == frozen_bytes


def test_prepare_rejects_changed_frozen_test_entry(tmp_path):
    entry = _base_entry(tmp_path, "paired-test", "doc-test", kind="paired", seed=1)
    entry["split"] = "test"
    result, output = prepare(tmp_path, [entry])
    assert result.returncode == 0, result.stderr

    # Replace the page image and update its checksum in the manifest.
    new_image = write_png(tmp_path / "images" / "paired-test.png", seed=99)
    entry["checksum"] = sha256(new_image)
    result_changed, _ = prepare(tmp_path, [entry])

    assert result_changed.returncode != 0
    assert "frozen" in result_changed.stderr.lower()


def test_prepare_rejects_moving_frozen_test_group_into_train(tmp_path):
    entry = _base_entry(tmp_path, "paired-test", "doc-test", kind="paired", seed=1)
    entry["split"] = "test"
    result, output = prepare(tmp_path, [entry])
    assert result.returncode == 0, result.stderr

    entry["split"] = "train"
    result_moved, _ = prepare(tmp_path, [entry])

    assert result_moved.returncode != 0
    assert "frozen" in result_moved.stderr.lower() or "test" in result_moved.stderr.lower()


# ---------------------------------------------------------------------------
# Slice 5: env intake, unpaired type isolation, frozen test training guard
# ---------------------------------------------------------------------------


def _env_manifest(tmp_path):
    paired = _base_entry(tmp_path, "paired-train", "doc-p", kind="paired", seed=11)
    paired["split"] = "train"
    unpaired = _base_entry(tmp_path, "unpaired-train", "doc-u", kind="unpaired", seed=12)
    unpaired["split"] = "train"
    pdf = _pdf_entry(tmp_path, "pdf-train", "doc-pdf", seed=13, pages=2)
    pdf["split"] = "train"
    paired_test = _base_entry(tmp_path, "paired-test", "doc-test", kind="paired", seed=14)
    paired_test["split"] = "test"
    entries = [paired, unpaired, pdf, paired_test]
    result, output = prepare(tmp_path, entries)
    assert result.returncode == 0, result.stderr
    return tmp_path / "manifest.json", output


def test_env_from_prepared_loads_all_entry_kinds_and_isolates_unpaired_types(tmp_path):
    manifest, output = _env_manifest(tmp_path)

    # Unpaired reward mode rejects any data entry carrying a clean reference
    # page at the interface layer, even when the entry is mixed into a split.
    with pytest.raises(ValueError, match="reference"):
        PyxisEnv.from_prepared(
            manifest=manifest, output_dir=output, split="train", mode="train", max_steps=3
        )

    entries = json.loads(Path(manifest).read_text(encoding="utf-8"))["entries"]
    unpaired_entries = [entry for entry in entries if entry["kind"] != "paired"]
    unpaired_manifest = write_manifest(tmp_path, unpaired_entries)
    result, unpaired_output = prepare(
        tmp_path, unpaired_entries, output_name="unpaired_prepared"
    )
    assert result.returncode == 0, result.stderr
    env = PyxisEnv.from_prepared(
        manifest=unpaired_manifest,
        output_dir=unpaired_output,
        split="train",
        mode="train",
        max_steps=3,
    )

    by_id = {sample.id: sample for sample in env.samples}
    assert set(by_id) == {
        "unpaired-train",
        "pdf-train#page0",
        "pdf-train#page1",
    }
    for unpaired_id, sample in by_id.items():
        assert not hasattr(sample, "reference")
        assert sample.kind.value in {"unpaired", "pdf"}
        assert sample.split.value == "train"

    for index, sample in enumerate(env.samples):
        obs, info = env.reset(page_index=index)
        assert env.observation_space.contains(obs)
        assert info["sample_id"] == sample.id
        assert info["sample_group"] == sample.group
        assert info["sample_split"] == "train"
        assert "reference" not in info


def test_env_train_mode_rejects_frozen_test_split_but_inference_allows_it(tmp_path):
    manifest, output = _env_manifest(tmp_path)

    with pytest.raises(ValueError, match="test"):
        PyxisEnv.from_prepared(
            manifest=manifest, output_dir=output, split="test", mode="train"
        )

    env = PyxisEnv.from_prepared(
        manifest=manifest,
        output_dir=output,
        split="test",
        mode="inference",
        reward_mode="paired",
        max_steps=3,
    )
    assert [sample.id for sample in env.samples] == ["paired-test"]
    assert env.samples[0].frozen is True
    obs, info = env.reset()
    assert info["sample_split"] == "test"
    assert info["sample_id"] == "paired-test"
    assert env.observation_space.contains(obs)


def test_prepare_rejects_reference_checksum_mismatch(tmp_path):
    entry = _base_entry(tmp_path, "e1", "group-a")
    (tmp_path / entry["reference_path"]).write_bytes(b"tampered reference")

    result, output = prepare(tmp_path, [entry])

    assert result.returncode != 0
    assert "reference checksum" in result.stderr.lower()
    assert not (output / "splits.json").exists()


def test_env_rechecks_source_policy_after_prepare(tmp_path):
    entry = _base_entry(tmp_path, "source-after", "source-group", seed=8)
    entry["split"] = "train"
    result, output = prepare(tmp_path, [entry])
    assert result.returncode == 0, result.stderr
    entry["source_id"] = "unknown-source-after-prepare"
    manifest = write_manifest(tmp_path, [entry])
    with pytest.raises(ValueError, match="unknown source_id"):
        PyxisEnv.from_prepared(
            manifest=manifest, output_dir=output, split="train", reward_mode="paired"
        )


def test_env_rechecks_synthetic_real_group_isolation_after_prepare(tmp_path):
    real = _base_entry(tmp_path, "real", "real-group", seed=9)
    real["split"] = "train"
    synthetic = _base_entry(tmp_path, "synthetic", "synthetic-group", seed=10)
    synthetic["split"] = "train"
    synthetic["synthetic"] = True
    truth = tmp_path / "truth.json"
    truth.write_text('{"synthetic": true}', encoding="utf-8")
    synthetic["truth_path"] = "truth.json"
    synthetic["truth_checksum"] = sha256(truth)
    result, output = prepare(tmp_path, [real, synthetic])
    assert result.returncode == 0, result.stderr
    synthetic["group"] = real["group"]
    manifest = write_manifest(tmp_path, [real, synthetic])
    with pytest.raises(ValueError, match="mixes synthetic and real"):
        PyxisEnv.from_prepared(
            manifest=manifest, output_dir=output, split="train", reward_mode="paired"
        )
