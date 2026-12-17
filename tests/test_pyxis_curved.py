"""Behavior tests for the curved unrolling action at the Pyxis env seam."""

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


def _curved_page(family: str = "cylinder", seed: int = 0, content: str = "text"):
    return _synth_spec(family, seed, content).image_rgb


def _flat_page(content: str = "text", seed: int = 0):
    return FlatPageRenderer().render(content, 480, 640, seed=seed)


def _env(page, *, mode: str = "train", max_steps: int = MAX_STEPS):
    return PyxisEnv(
        pages=[page],
        mode=mode,
        max_steps=max_steps,
        preview_size=PREVIEW_SIZE,
    )


def test_curved_action_improves_curved_page_and_rebuilds_from_original():
    spec = _synth_spec("cylinder", 0, "text")
    page = spec.image_rgb
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("curved")

    assert info["action_status"] == "improved"
    assert info["reason"]
    assert info["degradation_after"]["geometry"] < info["degradation_before"]["geometry"]
    assert info["degradation_after"]["total"] < info["degradation_before"]["total"]
    assert len(info["plan"]) == 1
    assert not np.array_equal(info["final_page"], page)
    # Isometric unroll: the rebuilt page matches the known flat source far
    # better than the deformed input does.
    source = spec.source_rgb
    before_mae = np.abs(page.astype(float) - source).mean()
    after_mae = np.abs(info["final_page"].astype(float) - source).mean()
    assert after_mae < before_mae * 0.25
    assert after_mae < 10.0
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize(
    "family,expected_model",
    [
        ("cylinder", "cylinder"),
        ("cone", "cone"),
        ("general_developable", "general_developable"),
    ],
)
def test_curved_action_auto_selects_surface_model(family, expected_model):
    spec = _synth_spec(family, 0, "text")
    env = _env(spec.image_rgb)
    env.reset()

    obs, _, _, _, info = env.step("curved")

    assert info["action_status"] == "improved"
    assert len(info["plan"]) == 1
    assert info["plan"][0]["kind"] == "unroll"
    assert info["plan"][0]["model"] == expected_model
    assert info["degradation_after"]["geometry"] < info["degradation_before"]["geometry"]
    source = spec.source_rgb
    after_mae = np.abs(info["final_page"].astype(float) - source).mean()
    assert after_mae < 10.0
    assert env.observation_space.contains(obs)


def test_curved_repeated_call_converges_without_changing_page():
    page = _curved_page("cylinder")
    env = _env(page)
    env.reset()
    _, _, _, _, first = env.step("curved")
    first_page = first["final_page"].copy()
    first_plan = tuple(first["plan"])

    obs, _, _, _, second = env.step("curved")

    assert second["action_status"] == "converged"
    assert second["reason"]
    assert np.array_equal(second["final_page"], first_page)
    assert tuple(second["plan"]) == first_plan
    assert second["steps_used"] == 2
    assert env.observation_space.contains(obs)


def test_curved_not_applicable_on_flat_page():
    page = _flat_page("text")
    env = _env(page)
    env.reset()

    _, _, _, _, info = env.step("curved")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def test_curved_not_applicable_on_low_cue_page():
    # A curved page with no dark canvas border: no boundary curves can be
    # extracted, so the action has no reliable cue and must not change state.
    page = _curved_page("cylinder").copy()
    background = np.array([32, 32, 32], dtype=np.int16)
    near_bg = np.max(np.abs(page.astype(np.int16) - background), axis=2) <= 24
    page[near_bg] = 255
    env = _env(page)
    env.reset()

    _, _, _, _, info = env.step("curved")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def _extreme_curved_page():
    width, height = 480, 640
    params = {"radius_ratio": 0.45, "depth_ratio": 1.3, "fill": 1.0}
    radius = params["radius_ratio"] * width
    depth = params["depth_ratio"] * width

    cross_section = deform.CylinderCrossSection(radius)
    params = deform.ProjectionFitter.fit(
        params, width, height, cross_section, focal=depth
    )
    deformation = deform.Deformation("cylinder", params, width, height)
    source = FlatPageRenderer().render("text", width, height, seed=0)
    return deformation.render(source), source


def test_curved_extreme_page_is_monotonic_or_not_applicable():
    page, source = _extreme_curved_page()
    env = _env(page)
    env.reset()

    obs, _, _, _, info = env.step("curved")

    assert info["action_status"] in {"improved", "not_applicable"}
    assert info["degradation_after"]["total"] <= info["degradation_before"]["total"]
    if info["action_status"] == "improved":
        assert info["degradation_after"]["geometry"] < info["degradation_before"]["geometry"]
        assert np.abs(info["final_page"].astype(float) - source).mean() < 10.0
    else:
        assert info["reason"]
        assert np.array_equal(info["final_page"], page)
        assert tuple(info["plan"]) == ()
    assert env.observation_space.contains(obs)


def test_curved_final_page_and_preview_rebuilt_from_original_and_plan():
    page = _curved_page("cylinder")
    env = _env(page)
    env.reset()
    obs, _, _, _, info = env.step("curved")
    final_page = info["final_page"]

    expected_preview = (
        cv2.resize(final_page, (PREVIEW_SIZE, PREVIEW_SIZE), interpolation=cv2.INTER_AREA)
        .astype(np.float32)
        / 255.0
    )
    assert np.allclose(obs["preview"], expected_preview, atol=1e-6)

    # A later no-op keeps the plan-rendered final page unchanged.
    _, _, _, _, nop_info = env.step("nop")
    assert np.array_equal(nop_info["final_page"], final_page)
    assert tuple(nop_info["plan"]) == tuple(info["plan"])


def test_flat_after_curved_converges_without_changing_plan():
    page = _curved_page("cylinder")
    env = _env(page)
    env.reset()
    _, _, _, _, curved = env.step("curved")
    curved_page = curved["final_page"].copy()
    curved_plan = tuple(curved["plan"])

    _, _, _, _, flat = env.step("flat")

    assert flat["action_status"] == "converged"
    assert np.array_equal(flat["final_page"], curved_page)
    assert tuple(flat["plan"]) == curved_plan
