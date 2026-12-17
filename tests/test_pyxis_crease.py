"""Behavior tests for the crease rectification action at the Pyxis env seam."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import pytest

from cassiopeia.synth import deform
from cassiopeia.synth.generator import SynthPageGenerator
from cassiopeia.synth.page import FlatPageRenderer
from pyxis.env import PyxisEnv

PREVIEW_SIZE = 64
MAX_STEPS = 4


@lru_cache(maxsize=None)
def _synth_spec(family: str, seed: int = 0, content: str = "text"):
    return SynthPageGenerator().generate(
        family=family, pages=1, seed=seed, content=content
    )[0]


def _crease_page(seed: int = 0, content: str = "text"):
    return _synth_spec("crease", seed, content).image_rgb


def _flat_page(content: str = "text", seed: int = 0):
    return FlatPageRenderer().render(content, 480, 640, seed=seed)


def _env(page, *, mode: str = "train", max_steps: int = MAX_STEPS):
    return PyxisEnv(
        pages=[page],
        mode=mode,
        max_steps=max_steps,
        preview_size=PREVIEW_SIZE,
    )


def test_crease_action_improves_creased_page_and_rebuilds_from_original():
    spec = _synth_spec("crease", 0, "text")
    page = spec.image_rgb
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("crease")

    assert info["action_status"] == "improved"
    assert info["reason"]
    assert info["degradation_after"]["geometry"] < info["degradation_before"]["geometry"]
    assert info["degradation_after"]["total"] < info["degradation_before"]["total"]
    assert len(info["plan"]) == 1
    assert info["plan"][0]["kind"] == "crease"
    assert not np.array_equal(info["final_page"], page)
    source = spec.source_rgb
    before_mae = np.abs(page.astype(float) - source).mean()
    after_mae = np.abs(info["final_page"].astype(float) - source).mean()
    assert after_mae < before_mae * 0.25
    assert after_mae < 10.0
    assert env.observation_space.contains(obs)


def test_crease_repeated_call_converges_without_changing_page():
    page = _crease_page(0)
    env = _env(page)
    env.reset()
    _, _, _, _, first = env.step("crease")
    first_page = first["final_page"].copy()
    first_plan = tuple(first["plan"])

    obs, _, _, _, second = env.step("crease")

    assert second["action_status"] == "converged"
    assert second["reason"]
    assert np.array_equal(second["final_page"], first_page)
    assert tuple(second["plan"]) == first_plan
    assert second["steps_used"] == 2
    assert env.observation_space.contains(obs)


def test_crease_not_applicable_on_flat_page():
    page = _flat_page("text")
    env = _env(page)
    env.reset()

    _, _, _, _, info = env.step("crease")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def test_crease_not_applicable_on_curved_page():
    page = _synth_spec("cylinder", 0, "text").image_rgb
    env = _env(page)
    env.reset()

    _, _, _, _, info = env.step("crease")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def test_crease_not_applicable_on_low_cue_page():
    page = _crease_page(0).copy()
    background = np.array([32, 32, 32], dtype=np.int16)
    near_bg = np.max(np.abs(page.astype(np.int16) - background), axis=2) <= 24
    page[near_bg] = 255
    env = _env(page)
    env.reset()

    _, _, _, _, info = env.step("crease")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def test_crease_not_applicable_on_shading_only_dark_band():
    """A curved page with a dark band has a ridge but no curvature sign change."""
    page = _synth_spec("cylinder", 0, "text").image_rgb.copy()
    height, width = page.shape[:2]
    xs = np.arange(width, dtype=float) + 0.5
    xc = 0.5 * width
    factor = 1.0 - 0.35 * np.exp(-((xs - xc) ** 2) / (2.0 * 3.0 ** 2))
    page = np.clip(page.astype(np.float32) * factor[None, :, None], 0, 255).astype(
        np.uint8
    )
    env = _env(page)
    env.reset()

    _, _, _, _, info = env.step("crease")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def test_crease_composes_with_prior_geometry_plan_and_rebuilds_from_original():
    spec = _synth_spec("crease", 0, "text")
    page = spec.image_rgb
    env = _env(page, max_steps=4)
    env.reset()
    _, _, _, _, flat = env.step("flat")
    assert flat["action_status"] == "improved"
    assert len(flat["plan"]) == 1

    obs, _, _, _, crease = env.step("crease")

    assert crease["action_status"] == "improved"
    assert len(crease["plan"]) == 2
    assert crease["plan"][0]["kind"] == "homography"
    assert crease["plan"][1]["kind"] == "crease"
    assert crease["degradation_after"]["geometry"] < crease["degradation_before"]["geometry"]
    source = spec.source_rgb
    after_mae = np.abs(crease["final_page"].astype(float) - source).mean()
    assert after_mae < 12.0
    assert env.observation_space.contains(obs)

    # The final page is rebuilt from the original page and the full plan.
    _, _, _, _, nop = env.step("nop")
    assert np.array_equal(nop["final_page"], crease["final_page"])
    assert tuple(nop["plan"]) == tuple(crease["plan"])


def test_crease_final_page_and_preview_rebuilt_from_original_and_plan():
    page = _crease_page(0)
    env = _env(page)
    env.reset()
    obs, _, _, _, info = env.step("crease")
    final_page = info["final_page"]

    expected_preview = (
        cv2.resize(final_page, (PREVIEW_SIZE, PREVIEW_SIZE), interpolation=cv2.INTER_AREA)
        .astype(np.float32)
        / 255.0
    )
    assert np.allclose(obs["preview"], expected_preview, atol=1e-6)

    _, _, _, _, nop_info = env.step("nop")
    assert np.array_equal(nop_info["final_page"], final_page)
    assert tuple(nop_info["plan"]) == tuple(info["plan"])


def test_flat_after_crease_converges_without_changing_plan():
    page = _crease_page(0)
    env = _env(page)
    env.reset()
    _, _, _, _, crease = env.step("crease")
    creased_page = crease["final_page"].copy()
    creased_plan = tuple(crease["plan"])

    _, _, _, _, flat = env.step("flat")

    assert flat["action_status"] == "converged"
    assert np.array_equal(flat["final_page"], creased_page)
    assert tuple(flat["plan"]) == creased_plan


def _extreme_crease_page():
    width, height = 480, 640
    params = {
        "crease_u_ratio": 0.3,
        "curvature_radius_ratio": 0.6,
        "jump_deg": 25.0,
        "tilt_deg": 8.0,
        "depth_ratio": 1.2,
        "fill": 1.0,
        "shading_strength": 0.35,
        "shading_sigma_px": 3.0,
    }
    cross_section = deform.CreaseCrossSection(params, width)
    params = deform.ProjectionFitter.fit(
        params, width, height, cross_section, focal=params["depth_ratio"] * width
    )
    deformation = deform.Deformation("crease", params, width, height)
    source = FlatPageRenderer().render("text", width, height, seed=0)
    return deformation.render(source), source


def test_crease_extreme_page_is_monotonic_or_not_applicable():
    page, source = _extreme_crease_page()
    env = _env(page)
    env.reset()

    obs, _, _, _, info = env.step("crease")

    assert info["action_status"] in {"improved", "not_applicable"}
    assert info["degradation_after"]["total"] <= info["degradation_before"]["total"]
    if info["action_status"] == "improved":
        assert info["degradation_after"]["geometry"] < info["degradation_before"]["geometry"]
        assert np.abs(info["final_page"].astype(float) - source).mean() < 12.0
    else:
        assert info["reason"]
        assert np.array_equal(info["final_page"], page)
        assert tuple(info["plan"]) == ()
    assert env.observation_space.contains(obs)


def test_crease_after_curved_does_not_worsen():
    """Curved rejects a crease fit or leaves a subsequent crease able to repair it."""
    page = _crease_page(0)
    env = _env(page)
    env.reset()
    _, _, _, _, curved = env.step("curved")
    curved_page = curved["final_page"].copy()
    curved_plan = tuple(curved["plan"])

    obs, _, _, _, info = env.step("crease")

    assert info["action_status"] in {"improved", "not_applicable", "converged"}
    assert info["reason"]
    assert info["degradation_after"]["total"] <= info["degradation_before"]["total"]
    if curved["action_status"] == "improved" or info["action_status"] == "improved":
        assert info["action_status"] == "improved"
        source = _synth_spec("crease", 0, "text").source_rgb
        assert np.abs(info["final_page"].astype(float) - source).mean() < 10.0
    else:
        assert np.array_equal(info["final_page"], curved_page)
        assert tuple(info["plan"]) == curved_plan
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_crease_improves_synth_crease_pages(seed):
    spec = _synth_spec("crease", seed, "text")
    env = _env(spec.image_rgb)
    env.reset()

    _, _, _, _, info = env.step("crease")

    assert info["action_status"] == "improved"
    assert info["degradation_after"]["geometry"] < info["degradation_before"]["geometry"]
    source = spec.source_rgb
    before_mae = np.abs(spec.image_rgb.astype(float) - source).mean()
    after_mae = np.abs(info["final_page"].astype(float) - source).mean()
    assert after_mae < before_mae * 0.25
    assert after_mae < 10.0
