"""Deterministic flat synthetic page renderer (content kinds).

A flat source page is a ``width x height`` RGB uint8 image. Kinds:

``text``
    Light paper with >= 5 horizontal lines of dark glyph-like marks drawn
    with OpenCV Hershey strokes (yielding distinct text lines and vertical
    strokes). Deterministic per ``seed``.
``blank``
    Plain light paper, no ink.
``photo``
    Text lines in the upper part plus a continuous-tone image region with
    many gray levels in the lower part.
``color``
    Dark text on yellowed, mildly uneven paper (per-channel gradient and
    vignette).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

CONTENTS = ("text", "blank", "photo", "color")

_PAPER_RGB = (250, 250, 250)
_INK_RGB = (25, 25, 25)

_WORDS = (
    "Theorem",
    "Linear",
    "matrix",
    "Height",
    "little",
    "Signal",
    "Table",
    "Figure",
    "Partial",
    "illumination",
    "Matrices",
    "algebra",
    "chapter",
    "vertical",
    "stroke",
    "column",
    "window",
    "height",
    "The",
    "and",
    "of",
    "in",
    "is",
    "with",
    "that",
    "this",
    "page",
    "scan",
    "binder",
    "surface",
    "curve",
    "system",
    "field",
    "line",
    "image",
    "method",
)


class TextLinePainter:
    """Draws deterministic lines of glyph-like words with Hershey strokes."""

    def paint(
        self, img, rng, *, x0, y0, avail_width, n_lines, line_step, font_scale,
        thickness, color,
    ):
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i in range(n_lines):
            line = self._make_line(rng, avail_width, font_scale, thickness)
            baseline = int(round(y0 + i * line_step))
            cv2.putText(
                img,
                line,
                (int(round(x0)), baseline),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    def _make_line(self, rng, avail_width, font_scale, thickness):
        font = cv2.FONT_HERSHEY_SIMPLEX
        line = ""
        while True:
            word = _WORDS[int(rng.integers(len(_WORDS)))]
            candidate = f"{line} {word}".strip()
            (text_w, _), _ = cv2.getTextSize(candidate, font, font_scale, thickness)
            if text_w > avail_width and line:
                break
            line = candidate
            if text_w >= avail_width * 0.80 or len(line) > 90:
                break
        return line


class FlatPageRenderer:
    """Deterministic flat synthetic source page renderer for all content kinds."""

    def __init__(self):
        self._text_painter = TextLinePainter()

    def render(self, content, width, height, seed=0):
        """Render a flat synthetic source page of kind ``content`` (RGB uint8)."""
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid page size {width}x{height}")
        if content not in CONTENTS:
            raise ValueError(
                f"unknown content kind {content!r}; expected one of {', '.join(CONTENTS)}"
            )
        seed = int(seed)
        if content == "blank":
            img = np.empty((height, width, 3), dtype=np.uint8)
            img[:, :] = _PAPER_RGB
            return img
        if content == "text":
            return self._render_text(width, height, seed)
        if content == "photo":
            return self._render_photo(width, height, seed)
        return self._render_color(width, height, seed)

    def _render_text(self, width, height, seed):
        rng = np.random.default_rng(seed)
        img = np.empty((height, width, 3), dtype=np.uint8)
        img[:, :] = _PAPER_RGB
        font_scale = 0.80 * (height / 640.0) * (width / 480.0) ** 0.25
        thickness = max(2, int(round(3 * height / 640.0)))
        x0 = 0.10 * width
        avail_width = 0.82 * width
        y0 = 0.14 * height
        line_step = 0.095 * height
        n_lines = 8 if height >= 500 else 6
        if y0 + (n_lines - 1) * line_step > 0.92 * height:
            n_lines = max(5, int((0.92 * height - y0) / line_step) + 1)
        self._text_painter.paint(
            img,
            rng,
            x0=x0,
            y0=y0,
            avail_width=avail_width,
            n_lines=n_lines,
            line_step=line_step,
            font_scale=font_scale,
            thickness=thickness,
            color=_INK_RGB,
        )
        return img

    def _render_photo(self, width, height, seed):
        rng = np.random.default_rng(seed)
        img = np.empty((height, width, 3), dtype=np.uint8)
        img[:, :] = _PAPER_RGB

        # Text lines in the upper part.
        font_scale = 0.78 * (height / 640.0) * (width / 480.0) ** 0.25
        thickness = max(2, int(round(3 * height / 640.0)))
        self._text_painter.paint(
            img,
            rng,
            x0=0.09 * width,
            y0=0.13 * height,
            avail_width=0.82 * width,
            n_lines=5,
            line_step=0.072 * height,
            font_scale=font_scale,
            thickness=thickness,
            color=_INK_RGB,
        )

        # Continuous-tone photo region in the lower part.
        px0 = int(round(0.08 * width))
        px1 = int(round(0.92 * width))
        py0 = int(round(0.48 * height))
        py1 = int(round(0.94 * height))
        ph = py1 - py0
        pw = px1 - px0
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float64)
        xn = xx / max(pw - 1, 1)
        yn = yy / max(ph - 1, 1)
        phase_x = float(rng.uniform(0.0, 2.0 * math.pi))
        phase_y = float(rng.uniform(0.0, 2.0 * math.pi))
        value = (
            110.0
            + 55.0 * np.sin(2.0 * math.pi * 1.2 * xn + phase_x) * (0.6 + 0.4 * yn)
            + 35.0 * np.cos(2.0 * math.pi * 1.4 * yn + phase_y)
            + 40.0 * (xn - 0.5)
            - 30.0 * yn
        )
        # A few smooth blobs for multi-level shape content.
        for _ in range(4):
            bx = float(rng.uniform(0.15, 0.85))
            by = float(rng.uniform(0.15, 0.85))
            br = float(rng.uniform(0.12, 0.28))
            amp = float(rng.uniform(-60.0, 60.0))
            value = value + amp * np.exp(
                -(((xn - bx) ** 2 + (yn - by) ** 2) / (2 * br * br))
            )
        value = np.clip(np.round(value), 15.0, 240.0).astype(np.uint8)
        img[py0:py1, px0:px1, :] = value[:, :, None]
        return img

    def _render_color(self, width, height, seed):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
        xn = xx / max(width - 1, 1)
        yn = yy / max(height - 1, 1)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        base = np.array([230.0, 215.0, 160.0])
        # Mild directional gradient, low-frequency unevenness, and vignette.
        uneven = (
            9.0 * np.sin(2.0 * math.pi * xn + phase) * np.cos(math.pi * yn)
            + 5.0 * (yn - 0.5)
        )
        vignette = -18.0 * ((xn - 0.5) ** 2 + (yn - 0.5) ** 2)
        delta = uneven + vignette
        img = np.empty((height, width, 3), dtype=np.float64)
        img[:, :, 0] = base[0] + delta
        img[:, :, 1] = base[1] + delta * 0.9
        img[:, :, 2] = base[2] + delta * 0.65
        img = np.clip(np.round(img), 0, 255).astype(np.uint8)

        rng_text = np.random.default_rng(seed + 9973)
        font_scale = 0.80 * (height / 640.0) * (width / 480.0) ** 0.25
        thickness = max(2, int(round(3 * height / 640.0)))
        self._text_painter.paint(
            img,
            rng_text,
            x0=0.10 * width,
            y0=0.14 * height,
            avail_width=0.82 * width,
            n_lines=8 if height >= 500 else 6,
            line_step=0.095 * height,
            font_scale=font_scale,
            thickness=thickness,
            color=(35, 30, 25),
        )
        return img
