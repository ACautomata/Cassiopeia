"""Behavior tests for the Pyxis environment seam (Gymnasium-style reset/step)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cassiopeia.geom.homography import FlatRectifier, PageBoundaryDetector
from pyxis.env import PyxisEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
PREVIEW_SIZE = 64
MAX_STEPS = 4
ACTIONS = ("nop", "flat", "curved", "crease", "photo")


def _run_pyxis(*args):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [sys.executable, "-m", "pyxis", *[str(a) for a in args]],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@lru_cache(maxsize=None)
def _synthetic_page(geometry, content, seed, width, height):
    out = Path(tempfile.mkdtemp(prefix="pyxis-env-page-"))
    result = _run_pyxis(
        "synthetic",
        "--output",
        out,
        "--count",
        1,
        "--seed",
        seed,
        "--content",
        content,
        "--geometry",
        geometry,
        "--width",
        width,
        "--height",
        height,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["entries"][0]
    return np.array(Image.open(out / entry["path"]).convert("RGB"), dtype=np.uint8)


def _flat_page(content="text", seed=0):
    return _synthetic_page("none", content, seed, 320, 420)


def _perspective_page(seed=0, content="text"):
    return _synthetic_page("homography", content, seed, 480, 640)


def _env(page=None, *, mode="train", max_steps=MAX_STEPS):
    if page is None:
        page = _flat_page()
    return PyxisEnv(
        pages=[page],
        mode=mode,
        max_steps=max_steps,
        preview_size=PREVIEW_SIZE,
    )


# ---------------------------------------------------------------------------
# Slice 1: reset, observation structure, immutable original
# ---------------------------------------------------------------------------


def test_reset_returns_fixed_shape_observation_and_public_info():
    page = _flat_page()
    env = _env(page)

    obs, info = env.reset()

    assert set(obs) == {"preview", "action_history", "remaining_steps"}
    assert obs["preview"].shape == (PREVIEW_SIZE, PREVIEW_SIZE, 3)
    assert obs["preview"].dtype == np.float32
    assert 0.0 <= float(obs["preview"].min()) and float(obs["preview"].max()) <= 1.0
    assert obs["action_history"].shape == (MAX_STEPS, 5)
    assert obs["action_history"].dtype == np.float32
    assert np.all(obs["action_history"] == 0.0)
    assert obs["remaining_steps"].shape == (1,)
    assert float(obs["remaining_steps"][0]) == 1.0

    assert env.observation_space.contains(obs)
    assert env.action_space.n == 5

    assert info["steps_used"] == 0
    assert info["remaining_steps"] == MAX_STEPS
    assert tuple(info["action_history"]) == ()
    assert tuple(info["plan"]) == ()
    assert info["termination_reason"] is None
    assert np.array_equal(info["final_page"], page)


def test_reset_clears_state_after_steps():
    env = _env(_perspective_page())
    env.reset()
    env.step("flat")
    env.step("nop")

    obs, info = env.reset()

    assert info["steps_used"] == 0
    assert tuple(info["action_history"]) == ()
    assert tuple(info["plan"]) == ()
    assert np.all(obs["action_history"] == 0.0)
    assert float(obs["remaining_steps"][0]) == 1.0


def test_original_page_cannot_be_modified_through_caller_array():
    page = _flat_page()
    snapshot = page.copy()
    env = _env(page)
    env.reset()

    page = np.zeros_like(page)

    _, _, _, _, info = env.step("nop")
    assert np.array_equal(info["final_page"], snapshot)


# ---------------------------------------------------------------------------
# Slice 2: nop dual semantics, max-step termination, all actions selectable
# ---------------------------------------------------------------------------


def test_train_nop_keeps_page_unchanged_and_continues_to_max_steps():
    page = _flat_page()
    env = _env(page, mode="train", max_steps=3)
    obs0, info0 = env.reset()
    original_preview = obs0["preview"].copy()

    for expected_steps in (1, 2):
        obs, reward, terminated, truncated, info = env.step("nop")
        assert not terminated and not truncated
        assert reward == 0.0
        assert info["steps_used"] == expected_steps
        assert info["action_status"] == "no_op"
        assert info["termination_reason"] is None
        assert np.array_equal(info["final_page"], page)
        assert np.array_equal(obs["preview"], original_preview)

    obs, reward, terminated, truncated, info = env.step("nop")
    assert not terminated and truncated
    assert info["termination_reason"] == "max_steps"
    assert info["steps_used"] == 3
    assert info["remaining_steps"] == 0
    assert float(obs["remaining_steps"][0]) == 0.0
    assert info["action_history"] == ("nop", "nop", "nop")
    assert np.array_equal(info["final_page"], page)


def test_inference_nop_terminates_immediately_with_current_final_page():
    page = _perspective_page()
    env = _env(page, mode="inference", max_steps=5)
    env.reset()
    _, _, _, _, flat_info = env.step("flat")
    flat_page = flat_info["final_page"].copy()
    assert not np.array_equal(flat_page, page)

    obs, reward, terminated, truncated, info = env.step("nop")

    assert terminated and not truncated
    assert info["termination_reason"] == "nop"
    assert info["action_status"] == "no_op"
    assert info["steps_used"] == 2
    assert info["action_history"] == ("flat", "nop")
    assert np.array_equal(info["final_page"], flat_page)
    assert env.observation_space.contains(obs)


def test_inference_terminates_at_max_steps():
    env = _env(_flat_page("blank"), mode="inference", max_steps=2)
    env.reset()
    _, _, terminated, truncated, info = env.step("flat")
    assert not terminated and not truncated
    _, _, terminated, truncated, info = env.step("flat")
    assert not terminated and truncated
    assert info["termination_reason"] == "max_steps"
    assert info["steps_used"] == 2


def test_all_five_actions_are_always_selectable():
    page = _perspective_page()
    for action_name in ACTIONS:
        env = _env(page, mode="train", max_steps=4)
        env.reset()
        obs, reward, terminated, truncated, info = env.step(action_name)
        assert env.observation_space.contains(obs)
        assert info["action"] == action_name
        assert info["action_history"] == (action_name,)
        assert info["steps_used"] == 1
        assert isinstance(info["reason"], str) and info["reason"]
        assert info["action_status"] in {"improved", "converged", "not_applicable", "no_op"}
        if action_name in {"curved", "crease"}:
            assert info["action_status"] == "not_applicable"
            assert np.array_equal(info["final_page"], page)
            assert tuple(info["plan"]) == ()
        if action_name == "photo":
            # The synthetic perspective page has no photometric degradation.
            assert info["action_status"] in {"converged", "not_applicable"}
            assert np.array_equal(info["final_page"], page)
            assert tuple(info["plan"]) == ()


def test_observation_history_and_remaining_steps_track_executed_actions():
    env = _env(_flat_page("blank"), mode="train", max_steps=4)
    env.reset()
    env.step("flat")
    env.step("nop")
    obs, _, _, _, info = env.step("photo")

    history = obs["action_history"]
    assert history.shape == (4, 5)
    assert np.array_equal(history[0], [0, 1, 0, 0, 0])
    assert np.array_equal(history[1], [1, 0, 0, 0, 0])
    assert np.array_equal(history[2], [0, 0, 0, 0, 1])
    assert np.all(history[3] == 0.0)
    assert np.isclose(float(obs["remaining_steps"][0]), 1 / 4)
    assert info["remaining_steps"] == 1


# ---------------------------------------------------------------------------
# Slice 3: flat action monotonic contract and rebuild from original + plan
# ---------------------------------------------------------------------------


def _background_fraction(rgb, background=(32, 32, 32), tol=24):
    diff = np.max(np.abs(rgb.astype(np.int16) - np.array(background, dtype=np.int16)), axis=2)
    return float(np.mean(diff <= tol))


def test_flat_improves_perspective_page_and_reports_degradation_drop():
    page = _perspective_page()
    env = _env(page, mode="train", max_steps=4)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("flat")

    assert info["action_status"] == "improved"
    assert info["reason"]
    assert info["degradation_after"]["geometry"] < info["degradation_before"]["geometry"]
    assert info["degradation_after"]["total"] < info["degradation_before"]["total"]
    assert not np.array_equal(info["final_page"], page)
    assert len(info["plan"]) == 1
    assert _background_fraction(info["final_page"]) < _background_fraction(page)
    assert env.observation_space.contains(obs)


def test_flat_repeated_call_converges_without_changing_page():
    page = _perspective_page()
    env = _env(page, mode="train", max_steps=4)
    env.reset()
    _, _, _, _, first = env.step("flat")
    first_page = first["final_page"].copy()
    first_plan = tuple(first["plan"])

    obs, reward, terminated, truncated, second = env.step("flat")

    assert second["action_status"] == "converged"
    assert second["reason"]
    assert np.array_equal(second["final_page"], first_page)
    assert tuple(second["plan"]) == first_plan
    assert second["steps_used"] == 2


def test_flat_not_applicable_on_page_without_detectable_boundary():
    page = _flat_page("blank")
    env = _env(page, mode="train", max_steps=4)
    env.reset()

    _, _, _, _, info = env.step("flat")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def test_final_page_and_preview_are_rebuilt_from_original_and_plan():

    page = _perspective_page()
    env = _env(page, mode="train", max_steps=4)
    env.reset()
    obs, _, _, _, info = env.step("flat")
    final_page = info["final_page"]

    # Independent reference: the product rectifier applied once to the original.
    boundary = PageBoundaryDetector(None).detect(page)
    expected = FlatRectifier(None).rectify(page, boundary).image
    assert np.array_equal(final_page, expected)

    expected_preview = (
        cv2.resize(final_page, (PREVIEW_SIZE, PREVIEW_SIZE), interpolation=cv2.INTER_AREA)
        .astype(np.float32)
        / 255.0
    )
    assert np.allclose(obs["preview"], expected_preview, atol=1e-6)


def test_flat_not_applicable_on_curved_page_boundary():
    page = _synthetic_page("cylinder", "text", 0, 480, 640)
    env = _env(page, mode="train", max_steps=4)
    env.reset()

    _, _, _, _, info = env.step("flat")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()
