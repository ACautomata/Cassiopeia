"""Behavior tests for the photometric restoration action at the env seam."""

from __future__ import annotations

import cv2
import numpy as np

from cassiopeia.geom.homography import PageBoundaryDetector
from cassiopeia.synth.generator import SynthPageGenerator
from cassiopeia.synth.page import FlatPageRenderer
from pyxis.env import PyxisEnv

PREVIEW_SIZE = 64
MAX_STEPS = 4


def _env(page, *, mode="train", max_steps=MAX_STEPS):
    return PyxisEnv(
        pages=[page],
        mode=mode,
        max_steps=max_steps,
        preview_size=PREVIEW_SIZE,
    )


def _gray(rgb):
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _illumination_field(height, width, lo=0.55, hi=1.0):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(width - 1, 1)
    yn = yy / max(height - 1, 1)
    return lo + (hi - lo) * (0.5 * xn + 0.5 * (1.0 - yn))


def _degraded_mono_page():
    base = FlatPageRenderer().render("text", 320, 420, seed=0).astype(np.float32)
    faded = 255.0 - (255.0 - base) * 0.45
    field = _illumination_field(420, 320, lo=0.55, hi=1.0)
    img = faded * field[..., None]
    rng = np.random.default_rng(7)
    img = img + rng.normal(0.0, 8.0, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def test_photo_improves_uneven_low_contrast_monochrome_page():
    page = _degraded_mono_page()
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("photo")

    assert info["action_status"] == "improved"
    assert info["reason"]
    assert (
        info["degradation_after"]["photometric"]
        < info["degradation_before"]["photometric"]
    )
    assert info["degradation_after"]["total"] < info["degradation_before"]["total"]
    assert info["degradation_after"]["content"] <= 0.05
    assert not np.array_equal(info["final_page"], page)
    assert len(info["plan"]) >= 1
    assert env.observation_space.contains(obs)

    # Independent content check: ink stays ink and contrast actually recovers.
    before_gray = _gray(page)
    after_gray = _gray(info["final_page"])
    local_before = cv2.GaussianBlur(before_gray, (0, 0), 15.0)
    local_after = cv2.GaussianBlur(after_gray, (0, 0), 15.0)
    ink_mask = before_gray < 0.75 * local_before
    assert ink_mask.mean() > 0.01
    assert float((after_gray[ink_mask] < 0.75 * local_after[ink_mask]).mean()) >= 0.9
    span_before = float(np.percentile(before_gray, 95) - np.percentile(before_gray, 1))
    span_after = float(np.percentile(after_gray, 95) - np.percentile(after_gray, 1))
    assert span_after > span_before


def test_photo_converges_on_clean_pages_without_changing_page():
    for content in ("text", "blank", "photo", "color"):
        page = FlatPageRenderer().render(content, 320, 420, seed=0)
        env = _env(page)
        env.reset()

        obs, reward, terminated, truncated, info = env.step("photo")

        assert info["action_status"] == "converged", content
        assert info["reason"], content
        assert np.array_equal(info["final_page"], page), content
        assert tuple(info["plan"]) == (), content
        assert env.observation_space.contains(obs)


def test_photo_repeated_call_converges_without_changing_page():
    page = _degraded_mono_page()
    env = _env(page)
    env.reset()
    _, _, _, _, first = env.step("photo")
    assert first["action_status"] == "improved"
    first_page = first["final_page"].copy()
    first_plan = tuple(first["plan"])

    obs, reward, terminated, truncated, second = env.step("photo")

    assert second["action_status"] == "converged"
    assert second["reason"]
    assert np.array_equal(second["final_page"], first_page)
    assert tuple(second["plan"]) == first_plan
    assert second["steps_used"] == 2
    assert env.observation_space.contains(obs)


def _degraded_color_page():
    base = FlatPageRenderer().render("color", 320, 420, seed=0).astype(np.float32)
    field = _illumination_field(420, 320, lo=0.5, hi=1.0)
    img = base * field[..., None]
    rng = np.random.default_rng(11)
    img = img + rng.normal(0.0, 5.0, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _degraded_photo_page():
    base = FlatPageRenderer().render("photo", 320, 420, seed=0).astype(np.float32)
    field = _illumination_field(420, 320, lo=0.55, hi=1.0)
    img = base * field[..., None]
    rng = np.random.default_rng(13)
    img = img + rng.normal(0.0, 6.0, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _full_bleed_photo_page():
    height, width = 420, 320
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / (width - 1)
    yn = yy / (height - 1)
    value = (
        120.0
        + 70.0 * np.sin(2.0 * np.pi * 1.3 * xn) * np.cos(2.0 * np.pi * 1.1 * yn)
        + 40.0 * (xn - 0.5)
    )
    value = np.clip(value, 20.0, 230.0)
    img = np.stack([value, value * 0.95, value * 0.85], axis=2)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _extreme_degradation_page():
    base = FlatPageRenderer().render("text", 320, 420, seed=0).astype(np.float32)
    faded = 255.0 - (255.0 - base) * 0.25
    field = _illumination_field(420, 320, lo=0.3, hi=1.0)
    img = faded * field[..., None]
    rng = np.random.default_rng(17)
    img = img + rng.normal(0.0, 15.0, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _normalized_chroma(rgb, mask):
    r = rgb[..., 0][mask].astype(np.float32)
    g = rgb[..., 1][mask].astype(np.float32)
    b = rgb[..., 2][mask].astype(np.float32)
    lum = np.maximum(0.299 * r + 0.587 * g + 0.114 * b, 1.0)
    return np.array([float(((r - g) / lum).mean()), float(((b - g) / lum).mean())])


def test_photo_improves_degraded_color_page_and_preserves_color():
    page = _degraded_color_page()
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("photo")

    assert info["action_status"] == "improved"
    assert (
        info["degradation_after"]["photometric"]
        < info["degradation_before"]["photometric"]
    )
    assert info["degradation_after"]["content"] <= 0.05
    assert not np.array_equal(info["final_page"], page)

    final = info["final_page"]
    before_gray = _gray(page)
    after_gray = _gray(final)
    # Paper brightens and becomes more even.
    assert float(np.percentile(after_gray, 95)) > float(np.percentile(before_gray, 95))
    # Colored content keeps its hue (no obvious cast).
    sat = page.max(axis=2).astype(np.int16) - page.min(axis=2).astype(np.int16)
    colored = (sat > 30) & (before_gray > 40) & (before_gray < 200)
    assert colored.mean() > 0.001
    shift = float(np.linalg.norm(_normalized_chroma(final, colored) - _normalized_chroma(page, colored)))
    assert shift < 0.12


def test_photo_improves_degraded_photo_page_without_flattening_photo():
    page = _degraded_photo_page()
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("photo")

    assert info["action_status"] == "improved"
    assert (
        info["degradation_after"]["photometric"]
        < info["degradation_before"]["photometric"]
    )
    assert info["degradation_after"]["content"] <= 0.05
    final = info["final_page"]

    # Continuous-tone photo region keeps its relative tonal contrast.
    region = (slice(230, 370), slice(45, 275))
    before_photo = _gray(page)[region]
    after_photo = _gray(final)[region]
    rel_before = float(np.percentile(before_photo, 95) - np.percentile(before_photo, 5)) / max(
        float(before_photo.mean()), 1.0
    )
    rel_after = float(np.percentile(after_photo, 95) - np.percentile(after_photo, 5)) / max(
        float(after_photo.mean()), 1.0
    )
    assert rel_after >= 0.8 * rel_before

    # Text ink above the photo is retained.
    before_gray = _gray(page)
    after_gray = _gray(final)
    local_before = cv2.GaussianBlur(before_gray, (0, 0), 15.0)
    local_after = cv2.GaussianBlur(after_gray, (0, 0), 15.0)
    ink_mask = (before_gray < 0.75 * local_before) & (np.arange(420)[:, None] < 200)
    assert ink_mask.mean() > 0.004
    assert float((after_gray[ink_mask] < 0.75 * local_after[ink_mask]).mean()) >= 0.9


def test_photo_not_applicable_on_full_bleed_photo_without_paper():
    page = _full_bleed_photo_page()
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("photo")

    assert info["action_status"] == "not_applicable"
    assert info["reason"]
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()


def test_photo_improves_extreme_degradation_page_and_preserves_ink():
    page = _extreme_degradation_page()
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("photo")

    assert info["action_status"] == "improved"
    assert (
        info["degradation_after"]["photometric"]
        < info["degradation_before"]["photometric"]
    )
    assert info["degradation_after"]["content"] <= 0.05
    before_gray = _gray(page)
    after_gray = _gray(info["final_page"])
    local_before = cv2.GaussianBlur(before_gray, (0, 0), 15.0)
    local_after = cv2.GaussianBlur(after_gray, (0, 0), 15.0)
    ink_mask = before_gray < 0.75 * local_before
    assert ink_mask.mean() > 0.004
    assert float((after_gray[ink_mask] < 0.75 * local_after[ink_mask]).mean()) >= 0.85


def test_photo_does_not_change_geometry_and_is_mode_independent():
    base = SynthPageGenerator().generate(family="homography", pages=1, seed=0, content="text")[0].image_rgb
    field = _illumination_field(640, 480, lo=0.55, hi=1.0)
    img = base.astype(np.float32) * field[..., None]
    rng = np.random.default_rng(23)
    img = img + rng.normal(0.0, 6.0, img.shape)
    page = np.clip(np.round(img), 0, 255).astype(np.uint8)

    results = {}
    for mode in ("train", "inference"):
        env = _env(page, mode=mode)
        env.reset()
        obs, reward, terminated, truncated, info = env.step("photo")
        results[mode] = info
        assert info["action_status"] == "improved"
        assert (
            info["degradation_after"]["photometric"]
            < info["degradation_before"]["photometric"]
        )
        assert info["degradation_after"]["content"] <= 0.05
        assert not terminated and not truncated
        # Only photometric ops are added; geometry is untouched.
        assert len(info["plan"]) >= 1
        assert all(op["kind"] != "homography" for op in info["plan"])
        before_quad = PageBoundaryDetector().detect(page).quad
        after_quad = PageBoundaryDetector().detect(info["final_page"]).quad
        assert before_quad is not None and after_quad is not None
        assert np.allclose(before_quad, after_quad, atol=2.0)

    assert results["train"]["action_status"] == results["inference"]["action_status"]
    assert tuple(results["train"]["plan"]) == tuple(results["inference"]["plan"])
    assert np.array_equal(results["train"]["final_page"], results["inference"]["final_page"])


def _faint_ink_page():
    height, width = 420, 320
    img = np.full((height, width, 3), 250, np.uint8)
    for y in range(40, 380, 40):
        cv2.line(img, (40, y), (280, y), (205, 205, 205), 1)
    img = img.astype(np.float32) * _illumination_field(height, width, lo=0.6, hi=1.0)[..., None]
    rng = np.random.default_rng(31)
    img = img + rng.normal(0.0, 10.0, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _large_photo_page():
    height, width = 420, 320
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / (width - 1)
    yn = yy / (height - 1)
    value = (
        120.0
        + 70.0 * np.sin(2.0 * np.pi * 1.3 * xn) * np.cos(2.0 * np.pi * 1.1 * yn)
        + 40.0 * (xn - 0.5)
    )
    value = np.clip(value, 20.0, 230.0)
    img = np.full((height, width, 3), 250, np.uint8)
    img[40:400, 20:300] = value[40:400, 20:300, None]
    img = img.astype(np.float32) * _illumination_field(height, width, lo=0.6, hi=1.0)[..., None]
    rng = np.random.default_rng(33)
    img = img + rng.normal(0.0, 5.0, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def test_photo_preserves_faint_ink_text():
    page = _faint_ink_page()
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("photo")

    assert info["action_status"] in {"improved", "not_applicable"}
    assert info["degradation_after"]["content"] <= 0.05
    before_gray = _gray(page)
    after_gray = _gray(info["final_page"])
    local_before = cv2.GaussianBlur(before_gray, (0, 0), 15.0)
    local_after = cv2.GaussianBlur(after_gray, (0, 0), 15.0)
    ink_mask = before_gray < 0.85 * local_before
    assert ink_mask.mean() > 0.005
    assert float((after_gray[ink_mask] < 0.85 * local_after[ink_mask]).mean()) >= 0.9


def test_photo_content_constraint_blocks_photo_flattening_candidate():
    page = _large_photo_page()
    env = _env(page)
    env.reset()

    obs, reward, terminated, truncated, info = env.step("photo")

    assert info["action_status"] == "not_applicable"
    assert info["reason"] == "content_preservation_violated"
    assert np.array_equal(info["final_page"], page)
    assert tuple(info["plan"]) == ()
