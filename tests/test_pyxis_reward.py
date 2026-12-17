"""Behavior tests for Pyxis terminal rewards at the environment seam."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from cassiopeia.synth.generator import SynthPageGenerator
from cassiopeia.synth.page import FlatPageRenderer
from pyxis.adapters.render import Cv2PageRenderer
from pyxis.core.actions import ActionStatus, RestorationAction
from pyxis.core.data import EntryKind, PairedSample, Split, UnpairedSample
from pyxis.core.degradation import RemainingDegradation
from pyxis.core.plan import PhotometricOp
from pyxis.core.tools import ToolOutcome, ToolReport
from pyxis.env import PyxisEnv

PREVIEW_SIZE = 64
MAX_STEPS = 4


def _flat_page(content="text", seed=0):
    return FlatPageRenderer().render(content, 320, 420, seed=seed)


def _perspective_page(seed=0, content="text"):
    return SynthPageGenerator().generate(family="homography", pages=1, seed=seed, content=content)[0].image_rgb


def _env(page=None, **kwargs):
    if page is None:
        page = _flat_page()
    return PyxisEnv(pages=[page], preview_size=PREVIEW_SIZE, **kwargs)


# ---------------------------------------------------------------------------
# Slice 1: reward mode selection, terminal-only settlement, equal step cost
# ---------------------------------------------------------------------------


def test_unpaired_reward_settles_only_at_terminal_and_charges_every_action():
    env = _env(
        _perspective_page(),
        mode="train",
        max_steps=3,
        reward_mode="unpaired",
        step_cost=0.25,
    )
    env.reset()

    _, r1, terminated, truncated, info1 = env.step("flat")
    assert not terminated and not truncated
    assert r1 == 0.0
    assert info1["reward_components"] is None

    _, r2, terminated, truncated, info2 = env.step("nop")
    assert not terminated and not truncated
    assert r2 == 0.0
    assert info2["reward_components"] is None

    _, r3, terminated, truncated, info3 = env.step("nop")
    assert not terminated and truncated
    components = info3["reward_components"]
    assert components is not None
    assert components["step_cost"] == pytest.approx(0.75)
    assert r3 == pytest.approx(components["quality_gain"] - 0.75)


def test_nop_steps_are_charged_the_same_cost_as_repair_actions():
    env = _env(
        _flat_page(),
        mode="train",
        max_steps=3,
        reward_mode="unpaired",
        step_cost=0.2,
    )
    env.reset()
    for _ in range(2):
        _, reward, terminated, truncated, _ = env.step("nop")
        assert reward == 0.0
    _, reward, terminated, truncated, info = env.step("nop")

    assert truncated
    assert info["reward_components"]["quality_gain"] == pytest.approx(0.0)
    assert info["reward_components"]["step_cost"] == pytest.approx(0.6)
    assert reward == pytest.approx(-0.6)


def test_inference_nop_terminates_and_settles_terminal_reward_with_step_cost():
    env = _env(
        _flat_page(),
        mode="inference",
        max_steps=5,
        reward_mode="unpaired",
        step_cost=0.3,
    )
    env.reset()

    _, reward, terminated, truncated, info = env.step("nop")

    assert terminated and not truncated
    assert info["reward_components"]["step_cost"] == pytest.approx(0.3)
    assert reward == pytest.approx(info["reward_components"]["quality_gain"] - 0.3)


def test_max_steps_is_only_a_termination_condition_not_a_reward_term():
    short = _env(
        _flat_page(),
        mode="train",
        max_steps=2,
        reward_mode="unpaired",
        step_cost=0.1,
    )
    long = _env(
        _flat_page(),
        mode="train",
        max_steps=4,
        reward_mode="unpaired",
        step_cost=0.1,
    )
    short.reset()
    long.reset()
    for _ in range(2):
        _, short_reward, _, _, short_info = short.step("nop")
    for _ in range(4):
        _, long_reward, _, _, long_info = long.step("nop")

    assert short_info["reward_components"]["quality_gain"] == pytest.approx(
        long_info["reward_components"]["quality_gain"]
    )
    assert short_reward == pytest.approx(-0.2)
    assert long_reward == pytest.approx(-0.4)


# ---------------------------------------------------------------------------
# Slice 2: paired terminal reward in unified reference coordinates
# ---------------------------------------------------------------------------


class DamageRenderer:
    """Test renderer that turns test-only photometric ops into page damage."""

    def __init__(self, preview_size=PREVIEW_SIZE):
        self.base = Cv2PageRenderer(preview_size=preview_size)

    def render(self, original, plan):
        page = np.array(original, dtype=np.uint8, copy=True)
        for op in plan.ops:
            if not isinstance(op, PhotometricOp):
                continue
            if op.kind == "test_crop_canvas":
                page = page[: page.shape[0] // 2, : page.shape[1] // 2].copy()
            elif op.kind == "test_zoom_crop":
                h, w = page.shape[:2]
                page = cv2.resize(
                    page[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4],
                    (w, h),
                    interpolation=cv2.INTER_LINEAR,
                )
            elif op.kind == "test_blur":
                page = cv2.GaussianBlur(page, (0, 0), 5.0)
            elif op.kind == "test_erase":
                page[:] = 255
            elif op.kind == "test_noise":
                rng = np.random.default_rng(0)
                noise = rng.integers(-40, 41, size=page.shape)
                page = np.clip(page.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            elif op.kind == "test_invert":
                page = 255 - page
        return page

    def preview(self, page):
        return self.base.preview(page)


class DamageInjector:
    def __init__(self, kind):
        self.action = RestorationAction.PHOTO
        self.kind = kind

    def apply(self, state):
        deg = RemainingDegradation()
        return ToolOutcome(
            plan=state.plan.append(PhotometricOp(kind=self.kind)),
            report=ToolReport(
                status=ActionStatus.IMPROVED,
                reason="test_damage",
                degradation_before=deg,
                degradation_after=deg,
            ),
        )


def _paired_env(page, reference, **kwargs):
    kwargs.setdefault("mode", "inference")
    kwargs.setdefault("max_steps", 3)
    kwargs.setdefault("reward_mode", "paired")
    kwargs.setdefault("step_cost", 0.05)
    damage_kind = kwargs.pop("damage_kind", None)
    if damage_kind is not None:
        kwargs.setdefault("renderer", DamageRenderer())
        kwargs.setdefault("tools", {RestorationAction.PHOTO: DamageInjector(damage_kind)})
    return PyxisEnv(pages=[page], references=[reference], preview_size=PREVIEW_SIZE, **kwargs)


def test_paired_reward_positive_when_flat_rectifies_toward_reference():
    spec = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0]
    env = _paired_env(spec.image_rgb, spec.source_rgb)
    env.reset()

    _, reward, terminated, truncated, info = env.step("flat")
    assert not terminated and not truncated
    assert reward == 0.0
    assert info["reward_components"] is None

    _, reward, terminated, truncated, info = env.step("nop")
    assert terminated
    components = info["reward_components"]
    assert "photometric_gain" not in components
    assert components["quality_gain"] > 0.0
    assert components["geometry_gain"] > 0.0
    assert components["final_geometry_error"] < components["original_geometry_error"]
    assert components["step_cost"] == pytest.approx(0.1)
    assert reward == pytest.approx(components["quality_gain"] - 0.1)
    assert reward > 0.0


@pytest.mark.parametrize(
    "damage_kind",
    ["test_crop_canvas", "test_zoom_crop", "test_blur", "test_erase"],
)
def test_paired_reward_does_not_give_positive_reward_for_damaged_final_page(damage_kind):
    reference = _flat_page()
    env = _paired_env(reference, reference, damage_kind=damage_kind)
    env.reset()

    env.step("photo")
    _, reward, terminated, truncated, info = env.step("nop")

    assert terminated
    assert info["reward_components"]["quality_gain"] <= 0.0
    assert reward < 0.0


def test_paired_reward_damage_after_rectification_lowers_reward():
    spec = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0]
    clean = _paired_env(spec.image_rgb, spec.source_rgb, max_steps=2)
    clean.reset()
    clean.step("flat")
    _, clean_reward, _, _, clean_info = clean.step("nop")

    damaged = _paired_env(
        spec.image_rgb, spec.source_rgb, damage_kind="test_blur", max_steps=2
    )
    damaged.reset()
    damaged.step("flat")
    _, damaged_reward, _, _, damaged_info = damaged.step("photo")

    assert clean_reward > 0.0
    assert damaged_reward < clean_reward
    assert (
        damaged_info["reward_components"]["quality_gain"]
        < clean_info["reward_components"]["quality_gain"]
    )


# ---------------------------------------------------------------------------
# Slice 3: unpaired reward components and content-damage protection
# ---------------------------------------------------------------------------


def test_unpaired_reward_reports_components_and_rewards_rectification():
    spec = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0]
    env = PyxisEnv(
        pages=[spec.image_rgb],
        mode="inference",
        max_steps=3,
        reward_mode="unpaired",
        step_cost=0.01,
        preview_size=PREVIEW_SIZE,
    )
    env.reset()
    _, reward, terminated, truncated, info = env.step("flat")
    assert reward == 0.0
    assert info["reward_components"] is None

    _, reward, terminated, truncated, info = env.step("nop")
    assert terminated
    components = info["reward_components"]
    assert {"geometry_gain", "photometric_gain", "content_penalty"} <= set(components)
    assert "original_geometry_error" not in components
    assert components["geometry_gain"] > 0.0
    assert components["content_penalty"] >= 0.0
    assert components["quality_gain"] > 0.0
    assert components["step_cost"] == pytest.approx(0.02)
    assert reward == pytest.approx(components["quality_gain"] - 0.02)
    assert reward > 0.0


@pytest.mark.parametrize(
    "damage_kind",
    [
        "test_crop_canvas",
        "test_zoom_crop",
        "test_blur",
        "test_erase",
        "test_noise",
        "test_invert",
    ],
)
def test_unpaired_reward_does_not_reward_damage_or_meaningless_pixel_change(damage_kind):
    page = _flat_page()
    env = PyxisEnv(
        pages=[page],
        mode="inference",
        max_steps=3,
        reward_mode="unpaired",
        step_cost=0.01,
        preview_size=PREVIEW_SIZE,
        renderer=DamageRenderer(),
        tools={RestorationAction.PHOTO: DamageInjector(damage_kind)},
    )
    env.reset()
    _, reward, terminated, truncated, info = env.step("photo")
    assert reward == 0.0
    _, reward, terminated, truncated, info = env.step("nop")

    assert terminated
    assert info["reward_components"]["quality_gain"] <= 0.0
    assert reward < 0.0


# ---------------------------------------------------------------------------
# Slice 4: reference information isolation and unpaired sample structure
# ---------------------------------------------------------------------------


def _unpaired_sample(page, sample_id="unpaired-0"):
    return UnpairedSample(
        id=sample_id,
        kind=EntryKind.UNPAIRED,
        group="group-0",
        split=Split.TRAIN,
        frozen=False,
        image=page,
        source="test",
        license="test",
        checksum="0" * 64,
    )


def _paired_sample(page, reference, sample_id="paired-0"):
    return PairedSample(
        id=sample_id,
        kind=EntryKind.PAIRED,
        group="group-0",
        split=Split.TRAIN,
        frozen=False,
        image=page,
        reference=reference,
        source="test",
        license="test",
        checksum="0" * 64,
        reference_checksum="1" * 64,
    )


def test_unpaired_sample_structurally_has_no_reference_page():
    page = _flat_page()
    sample = _unpaired_sample(page)

    assert not hasattr(sample, "reference")
    with pytest.raises(AttributeError):
        sample.reference
    assert np.array_equal(sample.image, page)

    paired = _paired_sample(page, page)
    assert np.array_equal(paired.reference, page)


def test_unpaired_env_rejects_reference_argument_and_paired_entries():
    page = _flat_page()
    reference = 255 - page
    with pytest.raises(ValueError):
        PyxisEnv(
            pages=[page],
            references=[page],
            reward_mode="unpaired",
            preview_size=PREVIEW_SIZE,
        )

    # Unpaired environments reject paired samples at the interface layer.
    with pytest.raises(ValueError, match="reference"):
        PyxisEnv(
            pages=[_paired_sample(page, reference)],
            reward_mode="unpaired",
            preview_size=PREVIEW_SIZE,
        )
    with pytest.raises(ValueError, match="reference"):
        PyxisEnv(
            samples=[_paired_sample(page, reference)],
            reward_mode="unpaired",
            preview_size=PREVIEW_SIZE,
        )

    # Reference-free views of the same page are accepted and expose no reference.
    unpaired_view = _paired_sample(page, reference).without_reference()
    assert not hasattr(unpaired_view, "reference")
    env_unpaired_input = PyxisEnv(
        pages=[_unpaired_sample(page)],
        reward_mode="unpaired",
        preview_size=PREVIEW_SIZE,
    )
    env_view_input = PyxisEnv(
        samples=[unpaired_view],
        reward_mode="unpaired",
        preview_size=PREVIEW_SIZE,
    )
    obs_a, info_a = env_unpaired_input.reset()
    obs_b, info_b = env_view_input.reset()
    assert env_unpaired_input.observation_space.contains(obs_a)
    assert "reference" not in info_a and "reference" not in info_b
    _assert_obs_equal(obs_a, obs_b)
    _, reward_a, _, _, info_a = env_unpaired_input.step("nop")
    _, reward_b, _, _, info_b = env_view_input.step("nop")
    assert reward_a == reward_b
    assert info_a["reward_components"] == info_b["reward_components"]


def test_paired_env_requires_a_reference_page():
    page = _flat_page()
    with pytest.raises(ValueError):
        PyxisEnv(pages=[page], reward_mode="paired", preview_size=PREVIEW_SIZE)
    with pytest.raises(ValueError):
        PyxisEnv(
            pages=[_unpaired_sample(page)],
            reward_mode="paired",
            preview_size=PREVIEW_SIZE,
        )


def test_paired_env_accepts_paired_sample_without_exposing_reference():
    spec = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0]
    env = PyxisEnv(
        samples=[_paired_sample(spec.image_rgb, spec.source_rgb)],
        mode="inference",
        max_steps=3,
        reward_mode="paired",
        step_cost=0.01,
        preview_size=PREVIEW_SIZE,
    )
    obs, info = env.reset()
    assert "reference" not in obs and "reference" not in info
    env.step("flat")
    _, reward, terminated, _, info = env.step("nop")
    assert terminated
    assert reward > 0.0


def test_changing_reference_does_not_affect_observation_tool_transition_or_intermediate_state():
    spec = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0]
    reference_a = spec.source_rgb.copy()
    reference_control = reference_a.copy()
    reference_b = 255 - reference_a

    env_a = PyxisEnv(
        pages=[spec.image_rgb],
        references=[reference_a],
        mode="train",
        max_steps=4,
        reward_mode="paired",
        step_cost=0.05,
        preview_size=PREVIEW_SIZE,
    )
    env_b = PyxisEnv(
        pages=[spec.image_rgb],
        references=[reference_b],
        mode="train",
        max_steps=4,
        reward_mode="paired",
        step_cost=0.05,
        preview_size=PREVIEW_SIZE,
    )
    env_control = PyxisEnv(
        pages=[spec.image_rgb],
        references=[reference_control],
        mode="train",
        max_steps=4,
        reward_mode="paired",
        step_cost=0.05,
        preview_size=PREVIEW_SIZE,
    )
    # Mutating the caller's reference array must not leak into the environment.
    reference_a[:] = 0

    obs_a, info_a = env_a.reset()
    obs_b, info_b = env_b.reset()
    assert "reference" not in obs_a and "reference" not in info_a
    _assert_obs_equal(obs_a, obs_b)
    _assert_info_equal(info_a, info_b)

    obs_a, reward_a, term_a, trunc_a, info_a = env_a.step("flat")
    obs_b, reward_b, term_b, trunc_b, info_b = env_b.step("flat")
    assert reward_a == reward_b == 0.0
    assert (term_a, trunc_a) == (term_b, trunc_b)
    _assert_obs_equal(obs_a, obs_b)
    _assert_info_equal(info_a, info_b)
    assert info_a["reward_components"] is None

    for step_index in range(2):
        obs_a, reward_a, term_a, trunc_a, info_a = env_a.step("nop")
        obs_b, reward_b, term_b, trunc_b, info_b = env_b.step("nop")
        assert reward_a == reward_b == 0.0
        assert not term_a and not trunc_a
        _assert_obs_equal(obs_a, obs_b)
        _assert_info_equal(info_a, info_b)

    obs_a, reward_a, term_a, trunc_a, info_a = env_a.step("nop")
    obs_b, reward_b, term_b, trunc_b, info_b = env_b.step("nop")
    assert trunc_a and trunc_b
    _assert_obs_equal(obs_a, obs_b)
    assert np.array_equal(info_a["final_page"], info_b["final_page"])
    assert tuple(info_a["plan"]) == tuple(info_b["plan"])
    assert info_a["action_history"] == info_b["action_history"]
    assert info_a["reward_components"]["quality_gain"] != info_b["reward_components"]["quality_gain"]

    env_control.reset()
    env_control.step("flat")
    for _ in range(3):
        _, control_reward, _, _, control_info = env_control.step("nop")
    assert reward_a == pytest.approx(control_reward)
    assert info_a["reward_components"] == control_info["reward_components"]


def _assert_obs_equal(obs_a, obs_b):
    assert set(obs_a) == set(obs_b)
    for key in obs_a:
        assert np.array_equal(obs_a[key], obs_b[key]), key


def _assert_info_equal(info_a, info_b):
    assert set(info_a) == set(info_b)
    for key in info_a:
        if key == "final_page":
            assert np.array_equal(info_a[key], info_b[key]), key
        else:
            assert info_a[key] == info_b[key], key


# ---------------------------------------------------------------------------
# Slice 5: unified tool target and reference-coordinate paired geometry
# ---------------------------------------------------------------------------


def test_tool_reports_use_unified_target_and_never_increase_total():
    spec = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0]
    env = PyxisEnv(
        pages=[spec.image_rgb], mode="train", max_steps=4, preview_size=PREVIEW_SIZE
    )
    for action in ("flat", "curved", "crease", "photo"):
        env.reset()
        _, _, _, _, info = env.step(action)
        before = info["degradation_before"]
        after = info["degradation_after"]
        assert {"geometry", "photometric", "content", "total"} <= set(before)
        assert {"geometry", "photometric", "content", "total"} <= set(after)
        assert after["total"] <= before["total"] + 1e-9, action
        if info["action_status"] == "improved":
            assert after["total"] < before["total"], action
            assert after["content"] <= before["content"] + 0.05, action


def test_paired_reward_crop_or_zoom_after_rectification_cannot_improve():
    spec = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0]
    clean = _paired_env(spec.image_rgb, spec.source_rgb, max_steps=2)
    clean.reset()
    clean.step("flat")
    _, clean_reward, _, _, clean_info = clean.step("nop")

    for damage_kind in ("test_crop_canvas", "test_zoom_crop"):
        damaged = _paired_env(
            spec.image_rgb, spec.source_rgb, damage_kind=damage_kind, max_steps=2
        )
        damaged.reset()
        damaged.step("flat")
        _, damaged_reward, _, _, damaged_info = damaged.step("photo")
        assert damaged_reward < clean_reward, damage_kind
        assert (
            damaged_info["reward_components"]["final_geometry_error"]
            >= clean_info["reward_components"]["final_geometry_error"] - 1e-9
        ), damage_kind
