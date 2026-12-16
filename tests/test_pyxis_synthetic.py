"""Behavior tests for the Pyxis synthetic degradation composer and manifest intake."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pyxis.env import PyxisEnv
from pyxis.adapters.synthetic import (
    generate_synthetic_pages,
    read_synthetic_truth,
    write_synthetic_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
WIDTH = 160
HEIGHT = 200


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


def _generate(**overrides):
    kwargs = dict(
        count=1,
        seed=0,
        content="text",
        geometry="none",
        photometric="none",
        width=WIDTH,
        height=HEIGHT,
    )
    kwargs.update(overrides)
    return generate_synthetic_pages(**kwargs)


# ---------------------------------------------------------------------------
# Slice 1: fixed-seed reproducibility and textbook content coverage
# ---------------------------------------------------------------------------


def test_fixed_seed_generates_reproducible_pages_for_all_contents():
    first = _generate(count=4, seed=11, content="mixed")
    second = _generate(count=4, seed=11, content="mixed")

    assert sorted(page.content for page in first) == ["blank", "color", "photo", "text"]
    for a, b in zip(first, second):
        assert a.source_rgb.shape == (HEIGHT, WIDTH, 3)
        assert a.source_rgb.dtype == np.uint8
        assert a.image_rgb.shape == (HEIGHT, WIDTH, 3)
        assert np.array_equal(a.source_rgb, b.source_rgb)
        assert np.array_equal(a.image_rgb, b.image_rgb)
        assert a.truth == b.truth

    other_seed = _generate(count=4, seed=12, content="mixed")
    assert not np.array_equal(first[0].source_rgb, other_seed[0].source_rgb)


def test_content_kinds_cover_text_photo_color_and_blank_pages():
    pages = {
        page.content: page
        for page in _generate(count=4, seed=3, content="mixed")
    }

    # Text page: light paper with dark ink strokes.
    text = pages["text"].source_rgb
    assert text.mean() > 150
    assert text.min() < 80

    # Blank page: uniform light paper, no ink.
    blank = pages["blank"].source_rgb
    assert blank.std() == 0.0
    assert blank.mean() > 200

    # Photo page: continuous tone with many distinct gray levels.
    photo = pages["photo"].source_rgb
    assert len(np.unique(photo)) > 60

    # Color page: yellowed paper with visible chroma.
    color = pages["color"].source_rgb.astype(np.int16)
    chroma = color.max(axis=2) - color.min(axis=2)
    assert float(chroma.mean()) > 20.0


# ---------------------------------------------------------------------------
# Slice 2: six geometric deformation families with exact parameters and truth
# ---------------------------------------------------------------------------


def test_six_geometry_families_are_composed_with_exact_truth():
    pages = _generate(count=6, seed=5, content="text", geometry="all")

    assert [page.geometry_family for page in pages] == [
        "similarity",
        "homography",
        "cylinder",
        "cone",
        "general_developable",
        "crease",
    ]
    for page in pages:
        geometry = page.truth["geometry"]
        assert geometry["family"] == page.geometry_family
        assert geometry["params"] == page.geometry_params
        assert geometry["params"]
        assert geometry["field"]["grid_u"]
        assert page.truth["degradation_order"] == [
            f"geometry:{page.geometry_family}"
        ]
        assert not np.array_equal(page.image_rgb, page.source_rgb)
        json.dumps(page.truth)

    again = _generate(count=6, seed=5, content="text", geometry="all")
    for a, b in zip(pages, again):
        assert a.geometry_params == b.geometry_params
        assert np.array_equal(a.image_rgb, b.image_rgb)
        assert a.truth == b.truth


# ---------------------------------------------------------------------------
# Slice 3: ordered photometric degradations with exact parameters and truth
# ---------------------------------------------------------------------------

ALL_PHOTOMETRIC = (
    "shadow",
    "uneven_illumination",
    "show_through",
    "noise",
    "jpeg",
    "moire",
)


def test_photometric_degradations_compose_in_declared_order_with_truth():
    page = _generate(
        seed=9,
        content="text",
        geometry="homography",
        photometric=ALL_PHOTOMETRIC,
    )[0]

    assert [op.kind for op in page.photometric_ops] == list(ALL_PHOTOMETRIC)
    assert [op["kind"] for op in page.truth["photometric"]] == list(ALL_PHOTOMETRIC)
    assert page.truth["degradation_order"] == [
        "geometry:homography",
        *ALL_PHOTOMETRIC,
    ]
    for op in page.truth["photometric"]:
        assert op["params"]
    json.dumps(page.truth)

    again = _generate(
        seed=9,
        content="text",
        geometry="homography",
        photometric=ALL_PHOTOMETRIC,
    )[0]
    assert np.array_equal(page.image_rgb, again.image_rgb)
    assert page.truth == again.truth


def test_photometric_order_is_respected_and_changes_the_result():
    noise = {"kind": "noise", "params": {"sigma": 10.0, "seed": 123}}
    jpeg = {"kind": "jpeg", "params": {"quality": 30}}
    first = _generate(content="text", photometric=[noise, jpeg])[0]
    second = _generate(content="text", photometric=[jpeg, noise])[0]

    assert [op["kind"] for op in first.truth["photometric"]] == ["noise", "jpeg"]
    assert [op["kind"] for op in second.truth["photometric"]] == ["jpeg", "noise"]
    assert first.truth["photometric"][0]["params"] == {"sigma": 10.0, "seed": 123}
    assert not np.array_equal(first.image_rgb, second.image_rgb)


def test_shadow_darkens_a_soft_band():
    page = _generate(
        content="blank",
        photometric=[
            {
                "kind": "shadow",
                "params": {
                    "strength": 0.4,
                    "center_x_ratio": 0.5,
                    "sigma_ratio": 0.1,
                },
            }
        ],
    )[0]
    image = page.image_rgb.astype(np.float64)
    center = image[:, WIDTH // 2 - 2 : WIDTH // 2 + 3].mean()
    edge = image[:, :5].mean()
    assert center < edge - 20
    assert image.mean() < page.source_rgb.mean()


def test_uneven_illumination_creates_a_smooth_gradient():
    page = _generate(
        content="blank",
        photometric=[
            {
                "kind": "uneven_illumination",
                "params": {
                    "gradient_x": -0.3,
                    "gradient_y": 0.0,
                    "vignette": 0.0,
                    "amplitude": 0.0,
                    "wavelength_ratio": 1.0,
                    "phase": 0.0,
                },
            }
        ],
    )[0]
    image = page.image_rgb.astype(np.float64)
    assert image[:, :5].mean() > image[:, -5:].mean() + 20
    assert image[:, :5].std() < 1.0


def test_show_through_adds_faint_mirrored_ghost_ink():
    page = _generate(
        content="text",
        photometric=[
            {
                "kind": "show_through",
                "params": {
                    "strength": 0.25,
                    "blur_sigma": 1.5,
                    "background_sigma": 8.0,
                },
            }
        ],
    )[0]
    source = page.source_rgb.astype(np.int16)
    image = page.image_rgb.astype(np.int16)
    ghost = image < source - 3
    assert ghost.any()
    assert image.mean() < source.mean()


def test_noise_adds_deterministic_gaussian_variation():
    spec = [{"kind": "noise", "params": {"sigma": 15.0, "seed": 7}}]
    page = _generate(content="blank", photometric=spec)[0]
    again = _generate(content="blank", photometric=spec)[0]
    diff = page.image_rgb.astype(np.float64) - page.source_rgb.astype(np.float64)
    assert np.array_equal(page.image_rgb, again.image_rgb)
    assert 10.0 < diff.std() < 20.0
    assert abs(diff.mean()) < 6.0


def test_jpeg_compression_degrades_more_at_lower_quality():
    source = _generate(content="text")[0].source_rgb
    low = _generate(
        content="text", photometric=[{"kind": "jpeg", "params": {"quality": 20}}]
    )[0]
    high = _generate(
        content="text", photometric=[{"kind": "jpeg", "params": {"quality": 95}}]
    )[0]
    low_err = np.abs(low.image_rgb.astype(np.int16) - source.astype(np.int16)).mean()
    high_err = np.abs(high.image_rgb.astype(np.int16) - source.astype(np.int16)).mean()
    assert low_err > high_err > 0.0


def test_moire_adds_periodic_interference_pattern():
    page = _generate(
        content="blank",
        photometric=[
            {
                "kind": "moire",
                "params": {
                    "amplitude": 0.2,
                    "frequency_x": 20.0,
                    "frequency_y": 0.0,
                    "angle_deg": 0.0,
                    "phase": 0.0,
                },
            }
        ],
    )[0]
    image = page.image_rgb.astype(np.float64)
    assert image.std() > 10.0
    assert image.max() - image.min() > 40.0
    assert abs(image.mean() - page.source_rgb.mean()) < 20.0


def test_unknown_photometric_degradation_is_rejected():
    with pytest.raises(ValueError, match="unknown photometric"):
        _generate(photometric="blur")


# ---------------------------------------------------------------------------
# Slice 4: synthetic samples enter the environment via the unified manifest
# ---------------------------------------------------------------------------


def test_synthetic_dataset_writes_manifest_truth_and_enters_env(tmp_path):
    out = tmp_path / "synth"
    dataset = write_synthetic_dataset(
        out,
        count=2,
        seed=21,
        content="mixed",
        geometry="homography",
        photometric=["shadow", "noise"],
        width=WIDTH,
        height=HEIGHT,
    )

    manifest = json.loads(Path(dataset.manifest_path).read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert len(manifest["entries"]) == 2
    for entry in manifest["entries"]:
        assert entry["synthetic"] is True
        assert entry["kind"] == "paired"
        assert entry["split"] == "train"
        assert entry["group"].startswith("synthetic/")
        assert "synthetic" in entry["source"].lower()
        assert entry["truth_path"].startswith("truth/")
        truth = read_synthetic_truth(out / entry["truth_path"])
        assert truth["synthetic"] is True
        assert truth["id"] == entry["id"]
        assert truth["degradation_order"] == [
            "geometry:homography",
            "shadow",
            "noise",
        ]
        assert truth["geometry"]["family"] == "homography"
        assert [op["kind"] for op in truth["photometric"]] == ["shadow", "noise"]

    prepared = tmp_path / "prepared"
    result = run_pyxis(
        "prepare", "--manifest", dataset.manifest_path, "--output", prepared
    )
    assert result.returncode == 0, result.stderr

    splits = json.loads((prepared / "splits.json").read_text(encoding="utf-8"))
    train_ids = {item["id"] for item in splits["splits"]["train"]}
    assert train_ids == {entry["id"] for entry in manifest["entries"]}
    assert all(item["synthetic"] is True for item in splits["splits"]["train"])
    assert splits["splits"]["test"] == []
    assert splits["splits"]["val"] == []
    frozen = json.loads((prepared / "frozen_test.json").read_text(encoding="utf-8"))
    assert frozen["entries"] == []

    env = PyxisEnv.from_prepared(
        manifest=dataset.manifest_path,
        output_dir=prepared,
        split="train",
        mode="train",
        max_steps=3,
        preview_size=32,
    )
    obs, info = env.reset(page_index=0)
    assert info["sample_id"].startswith("synthetic-")
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, step_info = env.step("nop")
    assert step_info["steps_used"] == 1
    assert env.observation_space.contains(obs)


def test_synthetic_dataset_files_are_byte_reproducible(tmp_path):
    kwargs = dict(
        count=2,
        seed=33,
        content="text",
        geometry="cylinder",
        photometric=["uneven_illumination", "jpeg"],
        width=WIDTH,
        height=HEIGHT,
    )
    first = write_synthetic_dataset(tmp_path / "a", **kwargs)
    second = write_synthetic_dataset(tmp_path / "b", **kwargs)

    assert Path(first.manifest_path).read_bytes() == Path(second.manifest_path).read_bytes()
    manifest = json.loads(Path(first.manifest_path).read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        assert (tmp_path / "a" / entry["truth_path"]).read_bytes() == (
            tmp_path / "b" / entry["truth_path"]
        ).read_bytes()
        assert (tmp_path / "a" / entry["path"]).read_bytes() == (
            tmp_path / "b" / entry["path"]
        ).read_bytes()


# ---------------------------------------------------------------------------
# Slice 5: synthetic isolation from real test data and truth integrity
# ---------------------------------------------------------------------------


def _write_png(path, seed=0, size=(32, 40)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(img).save(path)
    return path


def _real_paired_entry(tmp_path, entry_id, group, split=None, seed=0):
    image = _write_png(tmp_path / "real" / f"{entry_id}.png", seed=seed)
    reference = _write_png(tmp_path / "real" / f"{entry_id}-ref.png", seed=seed + 100)
    entry = {
        "id": entry_id,
        "kind": "paired",
        "source": "Pyxis test fixture (real scan)",
        "download_channel": "local fixture",
        "license": "CC0-1.0",
        "terms": "https://creativecommons.org/publicdomain/zero/1.0/",
        "license_status": "verified",
        "checksum": sha256(image),
        "group": group,
        "path": image.relative_to(tmp_path).as_posix(),
        "reference_path": reference.relative_to(tmp_path).as_posix(),
        "reference_checksum": sha256(reference),
    }
    if split is not None:
        entry["split"] = split
    return entry


def test_prepare_rejects_synthetic_entries_in_test_split(tmp_path):
    dataset = write_synthetic_dataset(
        tmp_path / "synth",
        count=1,
        seed=1,
        content="text",
        geometry="none",
        width=WIDTH,
        height=HEIGHT,
        split="test",
    )
    prepared = tmp_path / "prepared"
    result = run_pyxis(
        "prepare", "--manifest", dataset.manifest_path, "--output", prepared
    )
    assert result.returncode != 0
    assert "synthetic" in result.stderr.lower()
    assert not (prepared / "splits.json").exists()


def test_prepare_rejects_group_mixing_synthetic_and_real_entries(tmp_path):
    dataset = write_synthetic_dataset(
        tmp_path / "synth",
        count=1,
        seed=2,
        content="text",
        geometry="none",
        width=WIDTH,
        height=HEIGHT,
    )
    manifest = json.loads(Path(dataset.manifest_path).read_text(encoding="utf-8"))
    synthetic_group = manifest["entries"][0]["group"]
    manifest["entries"].append(
        _real_paired_entry(tmp_path / "synth", "real-1", synthetic_group, seed=5)
    )
    Path(dataset.manifest_path).write_text(json.dumps(manifest), encoding="utf-8")

    result = run_pyxis(
        "prepare", "--manifest", dataset.manifest_path, "--output", tmp_path / "prepared"
    )
    assert result.returncode != 0
    assert "mixes synthetic and real" in result.stderr.lower()


def test_prepare_rejects_tampered_synthetic_truth(tmp_path):
    dataset = write_synthetic_dataset(
        tmp_path / "synth",
        count=1,
        seed=3,
        content="text",
        geometry="none",
        width=WIDTH,
        height=HEIGHT,
    )
    manifest = json.loads(Path(dataset.manifest_path).read_text(encoding="utf-8"))
    truth_path = tmp_path / "synth" / manifest["entries"][0]["truth_path"]
    truth_path.write_text(truth_path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    result = run_pyxis(
        "prepare", "--manifest", dataset.manifest_path, "--output", tmp_path / "prepared"
    )
    assert result.returncode != 0
    assert "truth" in result.stderr.lower()


def test_real_test_set_stays_independent_from_synthetic_train_entries(tmp_path):
    dataset = write_synthetic_dataset(
        tmp_path / "synth",
        count=1,
        seed=4,
        content="text",
        geometry="none",
        width=WIDTH,
        height=HEIGHT,
    )
    manifest = json.loads(Path(dataset.manifest_path).read_text(encoding="utf-8"))
    manifest["entries"].append(
        _real_paired_entry(
            tmp_path / "synth", "real-test", "real-doc-a", split="test", seed=7
        )
    )
    Path(dataset.manifest_path).write_text(json.dumps(manifest), encoding="utf-8")

    prepared = tmp_path / "prepared"
    result = run_pyxis(
        "prepare", "--manifest", dataset.manifest_path, "--output", prepared
    )
    assert result.returncode == 0, result.stderr

    splits = json.loads((prepared / "splits.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in splits["splits"]["test"]] == ["real-test"]
    assert splits["splits"]["test"][0]["synthetic"] is False
    assert all(item["synthetic"] is True for item in splits["splits"]["train"])
    frozen = json.loads((prepared / "frozen_test.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in frozen["entries"]] == ["real-test"]


def test_synthetic_pages_support_tool_contract_property_tests(tmp_path):
    dataset = write_synthetic_dataset(
        tmp_path / "synth",
        count=1,
        seed=6,
        content="text",
        geometry="homography",
        photometric=["shadow", "noise"],
        width=WIDTH,
        height=HEIGHT,
    )
    prepared = tmp_path / "prepared"
    result = run_pyxis(
        "prepare", "--manifest", dataset.manifest_path, "--output", prepared
    )
    assert result.returncode == 0, result.stderr

    env = PyxisEnv.from_prepared(
        manifest=dataset.manifest_path,
        output_dir=prepared,
        split="train",
        mode="train",
        max_steps=4,
        preview_size=32,
    )
    env.reset()
    obs, reward, terminated, truncated, info = env.step("flat")
    assert info["action_status"] in {"improved", "converged", "not_applicable"}
    assert info["degradation_after"]["total"] <= info["degradation_before"]["total"]
    assert env.observation_space.contains(obs)
