"""Classical-CV shape-cue backend (T4, ADR 0004).

Only numpy and OpenCV are used: morphology, connected components and
line/curve fitting.  No deep-learning imports anywhere in this module.

Cue conventions
---------------
* Input image is BGR uint8.  Synth pages have a dark gray canvas background
  around the (possibly deformed) page; pages without such a background are
  treated as filling the whole frame (boundary rectangularity 1.0).
* Text lines are found by horizontally dilating the ink mask, keeping
  elongated line blobs, and fitting a robust quadratic baseline through the
  bottom edges of the individual glyph components (descenders trimmed).
* Signed per-line curvature is ``|kappa| * line_length`` (dimensionless),
  with positive sign when the baseline bows *away* from the page centre
  (outward).  This makes all text lines of a centered cylindrical page carry
  the same sign even though the image-space second derivative flips across
  the page centre.
* ``text_line_residual`` is the RMS perpendicular deviation of baseline
  glyph points from the best-fit straight line, normalized by page width.
* ``vertical_stroke_straightness`` is a length-weighted mean in [0, 1] where
  1.0 is a perfectly straight stroke.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from cassiopeia.cues.base import CueBackend, CueResult
from cassiopeia.geom.utils import DarkCanvasThresholds

CUE_DEFAULTS = {
    "min_text_lines": 3,
    "min_text_coverage": 0.02,
    "ink_background_diff": 40,
    "line_dilate_width_frac": 0.035,
    "line_dilate_height_frac": 0.012,
    "line_min_width_frac": 0.15,
    "line_min_area": 30,
    "line_max_height_frac": 0.16,
    "line_min_letter_area": 8,
    "line_bin_points": 9,
    "vertical_stroke_length_frac": 0.018,
    "vertical_stroke_max_angle_deg": 35.0,
    "vertical_stroke_max_width_frac": 0.05,
    "curvature_sign_eps": 0.03,
}


class CueSettings:
    """Merged ``[cues]`` configuration with built-in defaults."""

    @classmethod
    def from_config(cls, cfg=None) -> dict:
        merged = dict(CUE_DEFAULTS)
        if isinstance(cfg, dict):
            section = cfg.get("cues")
            if isinstance(section, dict):
                merged.update(section)
        return merged


class BgrImage:
    """Coercion of arbitrary image arrays into contiguous BGR uint8 rasters."""

    @classmethod
    def coerce(cls, image) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
        else:
            raise ValueError(f"unsupported image shape {arr.shape!r}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)


class BoundaryQuad:
    """Page-boundary quadrilateral ordered TL, TR, BR, BL (image coordinates)."""

    @classmethod
    def ordered(cls, quad) -> list[np.ndarray]:
        """Order 4 points as TL, TR, BR, BL (image coordinates)."""
        pts = np.asarray(quad, dtype=float).reshape(4, 2)
        by_y = pts[np.argsort(pts[:, 1], kind="stable")]
        top = by_y[:2]
        bottom = by_y[2:]
        top = top[np.argsort(top[:, 0], kind="stable")]
        bottom = bottom[np.argsort(bottom[:, 0], kind="stable")]
        return [top[0], top[1], bottom[1], bottom[0]]

    @staticmethod
    def distance_to_segment(points, a, b) -> np.ndarray:
        ab = b - a
        denom = float(ab @ ab)
        if denom <= 1e-12:
            return np.linalg.norm(points - a, axis=1)
        t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        return np.linalg.norm(points - proj, axis=1)


@dataclass
class PageBoundaryCues:
    """Page mask and page-quad metrics detected from a cue image."""

    mask: np.ndarray
    area_px: float
    found: bool
    quad: list[list[float]] | None
    quad_residual: float | None
    rectangularity: float | None


class CuePageBoundaryDetector:
    """Detects the page mask and page-quad metrics on a dark-canvas cue image."""

    def __init__(self, cue_cfg, dark_cfg=None):
        self._cue_cfg = cue_cfg
        self._dark_cfg = (
            dark_cfg if dark_cfg is not None else DarkCanvasThresholds.from_config(None)
        )

    def detect(self, bgr) -> PageBoundaryCues:
        cue_cfg = self._cue_cfg
        dark_cfg = self._dark_cfg
        height, width = bgr.shape[:2]
        border = np.concatenate(
            [bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]], axis=0
        ).astype(np.float32)
        bg = np.median(border, axis=0)
        near_bg = (
            np.abs(border - bg[None, :]).max(axis=1)
            < float(dark_cfg["dark_canvas_background_tolerance"])
        ).mean()
        dark_canvas = (
            float(bg.mean()) < float(dark_cfg["dark_canvas_max_mean"])
            and float(near_bg) > float(dark_cfg["dark_canvas_border_uniformity_min"])
        )

        if not dark_canvas:
            mask = np.full((height, width), 255, dtype=np.uint8)
            quad = [[0.0, 0.0], [float(width), 0.0], [float(width), float(height)],
                    [0.0, float(height)]]
            return PageBoundaryCues(
                mask=mask,
                area_px=float(width * height),
                found=True,
                quad=quad,
                quad_residual=0.0,
                rectangularity=1.0,
            )

        diff = np.abs(bgr.astype(np.int16) - bg[None, None, :].astype(np.int16))
        fg = (diff.max(axis=2) > float(cue_cfg["ink_background_diff"])).astype(np.uint8)
        fg *= 255
        close_kernel = np.ones((5, 5), dtype=np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, close_kernel)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            mask = np.full((height, width), 255, dtype=np.uint8)
            return PageBoundaryCues(
                mask=mask,
                area_px=float(height * width),
                found=False,
                quad=None,
                quad_residual=None,
                rectangularity=None,
            )
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < 0.15 * width * height:
            mask = np.full((height, width), 255, dtype=np.uint8)
            return PageBoundaryCues(
                mask=mask,
                area_px=float(height * width),
                found=False,
                quad=None,
                quad_residual=None,
                rectangularity=None,
            )

        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

        perimeter = cv2.arcLength(contour, True)
        quad_pts = None
        if perimeter > 0:
            for frac in np.linspace(0.005, 0.08, 40):
                approx = cv2.approxPolyDP(contour, float(frac * perimeter), True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad_pts = approx.reshape(4, 2).astype(float)
                    break
        if quad_pts is None:
            rect = cv2.minAreaRect(contour)
            quad_pts = cv2.boxPoints(rect).astype(float)
        ordered = BoundaryQuad.ordered(quad_pts)

        contour_pts = contour.reshape(-1, 2).astype(float)
        edge_dists = []
        for i in range(4):
            a = ordered[i]
            b = ordered[(i + 1) % 4]
            edge_dists.append(BoundaryQuad.distance_to_segment(contour_pts, a, b))
        min_dist = np.min(np.stack(edge_dists, axis=0), axis=0)
        quad_residual = float(
            np.sqrt(np.mean(min_dist ** 2)) / math.sqrt(max(area, 1.0))
        )

        rect = cv2.minAreaRect(contour)
        rect_area = float(rect[1][0] * rect[1][1])
        rectangularity = float(np.clip(area / max(rect_area, 1e-9), 0.0, 1.0))
        quad = [[float(p[0]), float(p[1])] for p in ordered]
        return PageBoundaryCues(
            mask=mask,
            area_px=area,
            found=True,
            quad=quad,
            quad_residual=quad_residual,
            rectangularity=rectangularity,
        )


class InkMaskExtractor:
    """Extracts an ink mask from a grayscale page inside the page mask."""

    def extract(self, gray, mask) -> np.ndarray:
        eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        inside = eroded > 0
        if not inside.any():
            return np.zeros_like(gray, dtype=np.uint8)
        vals = gray[inside]
        try:
            thr, _ = cv2.threshold(
                np.ascontiguousarray(vals.reshape(-1, 1)), 0, 255,
                cv2.THRESH_BINARY | cv2.THRESH_OTSU,
            )
            thr = float(thr)
        except cv2.error:
            thr = 0.0
        if thr <= 1.0:
            paper = float(np.median(vals))
            thr = max(1.0, paper - 25.0)
        ink = ((gray.astype(np.float32) < thr) & inside).astype(np.uint8) * 255
        return ink


class RobustBaselineFitter:
    """Fits a robust quadratic baseline to glyph bottom points."""

    def fit(self, points, page_width, page_center_y, n_bins=9):
        """Fit a robust quadratic baseline to glyph bottom points.

        Returns a dict with curvature, residual, slope angle, polyline points and
        midpoint/offset metadata; or None when there are too few points.
        """
        if len(points) < 3:
            return None
        pts = np.asarray(points, dtype=float)
        x = pts[:, 0]
        y = pts[:, 1]
        x_min = float(x.min())
        x_max = float(x.max())
        length = x_max - x_min
        if length < 4.0:
            return None
        x_mid = 0.5 * (x_min + x_max)
        half = max(length / 2.0, 1e-6)
        t = (x - x_mid) / half

        weights = np.ones(len(x), dtype=bool)
        use_quad = len(x) >= 4
        deg = 2 if use_quad else 1
        for _ in range(4):
            if weights.sum() < deg + 1:
                break
            coef = np.polyfit(t[weights], y[weights], deg)
            resid = y - np.polyval(coef, t)
            med = float(np.median(resid[weights]))
            mad = float(np.median(np.abs(resid[weights] - med))) + 1e-3
            thr = max(2.5, 3.0 * 1.4826 * mad)
            new_weights = np.abs(resid - med) < thr
            if new_weights.sum() < deg + 1:
                new_weights = np.abs(resid - med) < max(4.0, 4.0 * 1.4826 * mad)
            if np.array_equal(new_weights, weights):
                break
            weights = new_weights
        if weights.sum() < deg + 1:
            weights = np.ones(len(x), dtype=bool)
        coef = np.polyfit(t[weights], y[weights], deg)
        if deg == 2:
            a2, a1, a0 = (float(coef[0]), float(coef[1]), float(coef[2]))
        else:
            a2, a1, a0 = 0.0, float(coef[0]), float(coef[1])

        # Straightness residual: RMS perpendicular deviation from the TLS line.
        xi = x[weights]
        yi = y[weights]
        if len(xi) < 3:
            xi, yi = x, y
        centered = np.vstack([xi - xi.mean(), yi - yi.mean()]).T
        try:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            direction = vt[0]
        except np.linalg.LinAlgError:
            direction = np.array([1.0, 0.0])
        normal = np.array([-direction[1], direction[0]])
        perp = centered @ normal
        residual = float(np.sqrt(np.mean(perp ** 2)) / max(page_width, 1.0))

        if abs(direction[0]) > 1e-9:
            slope = float(direction[1] / direction[0])
        else:
            slope = float(np.sign(direction[1]) * 1e9) if direction[1] != 0 else 0.0
        slope_angle_deg = float(math.degrees(math.atan(slope)))

        slope_deriv = a1 / half
        kappa = (2.0 * a2 / (half ** 2)) / ((1.0 + slope_deriv ** 2) ** 1.5)
        curvature_mag = abs(kappa) * length
        sag = -a2  # midpoint deviation from the chord, in pixels (up positive)
        mid_y = a0
        offset = mid_y - float(page_center_y)
        if abs(sag) < 0.5 or abs(offset) < 8.0:
            signed_curvature = 0.0
        else:
            outward = 1.0 if np.sign(sag) == np.sign(offset) else -1.0
            signed_curvature = float(curvature_mag * outward)

        n_bins = max(2, int(n_bins))
        xs_sample = np.linspace(x_min, x_max, n_bins)
        ts = (xs_sample - x_mid) / half
        ys_sample = np.polyval(coef, ts)
        polyline = [[float(px), float(py)] for px, py in zip(xs_sample, ys_sample)]

        return {
            "curvature": float(signed_curvature),
            "curvature_mag": float(curvature_mag),
            "residual": residual,
            "slope_angle_deg": slope_angle_deg,
            "points": polyline,
            "x_range": [x_min, x_max],
            "y": float(mid_y),
            "sag": float(sag),
        }


@dataclass
class TextLineExtraction:
    """Detected text lines and the fraction of page area covered by their ink."""

    lines: list[dict]
    coverage: float


class TextLineExtractor:
    """Detects text lines and baseline statistics from an ink mask."""

    def __init__(self):
        self._baseline_fitter = RobustBaselineFitter()

    def extract(self, ink, page_area, page_center_y, width, height, cue_cfg):
        """Detect text lines and baseline stats."""
        kw = max(3, int(round(float(cue_cfg["line_dilate_width_frac"]) * width)))
        kh = max(2, int(round(float(cue_cfg["line_dilate_height_frac"]) * height)))
        kernel = np.ones((kh, kw), dtype=np.uint8)
        dilated = cv2.dilate(ink, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, 8)
        min_width = float(cue_cfg["line_min_width_frac"]) * width
        max_height = float(cue_cfg["line_max_height_frac"]) * height
        min_area = float(cue_cfg["line_min_area"])
        min_letter_area = float(cue_cfg.get("line_min_letter_area", 8))

        bins = int(cue_cfg.get("line_bin_points", 9))
        lines = []
        covered_ink = 0
        for label in range(1, n):
            x0, y0, w, h, area = stats[label]
            if w < min_width or h > max_height or h < 2 or area < min_area:
                continue
            comp = ((ink > 0) & (labels == label)).astype(np.uint8)
            ink_count = int(comp.sum())
            if ink_count < min_area:
                continue
            ln, llab, lstats, _ = cv2.connectedComponentsWithStats(comp, 8)
            points = []
            for j in range(1, ln):
                lx, ly, lw, lh, la = lstats[j]
                if la < min_letter_area:
                    continue
                points.append((lx + lw / 2.0, float(ly + lh - 1)))
            if len(points) < 3:
                continue
            fit = self._baseline_fitter.fit(
                points, float(width), page_center_y, bins
            )
            if fit is None:
                continue
            fit["n_letters"] = len(points)
            # Raw glyph bottom-centre points, kept for the T8 crease curvature
            # evidence (the polyline ``points`` above are binned fit samples).
            fit["glyph_points"] = [[float(px), float(py)] for px, py in points]
            lines.append(fit)
            covered_ink += ink_count

        lines.sort(key=lambda line: line["y"])
        coverage = float(covered_ink) / max(float(page_area), 1.0)
        return TextLineExtraction(lines=lines, coverage=coverage)


class VerticalStrokeExtractor:
    """Detects straight vertical strokes from an ink mask."""

    def extract(self, ink, width, height, cue_cfg) -> list[dict]:
        vlen = max(5, int(round(float(cue_cfg["vertical_stroke_length_frac"]) * height)))
        kernel = np.ones((vlen, 1), dtype=np.uint8)
        opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
        max_angle = float(cue_cfg["vertical_stroke_max_angle_deg"])
        max_height = float(cue_cfg["line_max_height_frac"]) * height
        max_width = float(cue_cfg["vertical_stroke_max_width_frac"]) * width
        strokes = []
        for label in range(1, n):
            x0, y0, w, h, area = stats[label]
            if h < vlen or h > max_height or w > max_width:
                continue
            if h < 1.5 * w:
                continue
            ys, xs = np.nonzero(labels == label)
            rows = np.unique(ys)
            if len(rows) < 4:
                continue
            cx = np.array([xs[ys == row].mean() for row in rows], dtype=float)
            cy = rows.astype(float)
            pts = np.vstack([cx, cy]).T
            mean_pt = pts.mean(axis=0)
            centered = pts - mean_pt
            try:
                _, _, vt = np.linalg.svd(centered, full_matrices=False)
                direction = vt[0]
            except np.linalg.LinAlgError:
                continue
            if direction[1] < 0:
                direction = -direction
            angle_deg = float(
                math.degrees(math.atan2(abs(direction[0]), abs(direction[1])))
            )
            if angle_deg > max_angle:
                continue
            normal = np.array([-direction[1], direction[0]])
            perp = centered @ normal
            rms = float(np.sqrt(np.mean(perp ** 2)))
            proj = centered @ direction
            length = float(proj.max() - proj.min())
            if length <= 0.0:
                continue
            straightness = float(max(0.0, 1.0 - rms / (0.25 * length)))
            p0 = mean_pt + direction * float(proj.min())
            p1 = mean_pt + direction * float(proj.max())
            strokes.append(
                {
                    "segment": [[float(p0[0]), float(p0[1])], [float(p1[0]), float(p1[1])]],
                    "direction": [float(direction[0]), float(direction[1])],
                    "angle_deg": angle_deg,
                    "length": length,
                    "straightness": straightness,
                }
            )
        return strokes


class ClassicalBackend(CueBackend):
    """Default classical-CV cue extraction backend."""

    name = "classical"

    def __init__(self):
        self._ink_extractor = InkMaskExtractor()
        self._text_line_extractor = TextLineExtractor()
        self._stroke_extractor = VerticalStrokeExtractor()

    def extract(self, image_bgr, cfg=None) -> CueResult:
        cue_cfg = CueSettings.from_config(cfg)
        bgr = BgrImage.coerce(image_bgr)
        height, width = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        dark_cfg = DarkCanvasThresholds.from_config(cfg)
        boundary = CuePageBoundaryDetector(cue_cfg, dark_cfg).detect(bgr)
        mask = boundary.mask
        if mask.any():
            ys, _ = np.nonzero(mask)
            page_center_y = float(ys.mean())
        else:
            page_center_y = height / 2.0

        ink = self._ink_extractor.extract(gray, mask)
        text_lines = self._text_line_extractor.extract(
            ink, boundary.area_px, page_center_y, width, height, cue_cfg
        )
        lines = text_lines.lines
        coverage = text_lines.coverage
        strokes = self._stroke_extractor.extract(ink, width, height, cue_cfg)

        text_line_count = len(lines)
        curvatures = np.array([line["curvature"] for line in lines], dtype=float)
        residuals = [line["residual"] for line in lines]
        slopes = [abs(line["slope_angle_deg"]) for line in lines]
        if text_line_count > 0:
            curvature_mean = float(curvatures.mean())
            curvature_abs_mean = float(np.abs(curvatures).mean())
            sign_eps = float(cue_cfg["curvature_sign_eps"])
            significant = curvatures[np.abs(curvatures) >= sign_eps]
            if len(significant) == 0:
                sign_consistency = 1.0
            else:
                sign_consistency = float(
                    max((significant > 0).mean(), (significant < 0).mean())
                )
            text_line_residual = float(np.mean(residuals))
            horizontal_slope_mean_deg = float(np.mean(slopes))
        else:
            curvature_mean = 0.0
            curvature_abs_mean = 0.0
            sign_consistency = 0.0
            text_line_residual = None
            horizontal_slope_mean_deg = None

        if strokes:
            lengths = np.array([s["length"] for s in strokes], dtype=float)
            straight = np.array([s["straightness"] for s in strokes], dtype=float)
            stroke_straightness = float(np.average(straight, weights=lengths))
            stroke_angle = float(np.mean([s["angle_deg"] for s in strokes]))
        else:
            stroke_straightness = 0.0
            stroke_angle = None

        sufficiency = bool(
            text_line_count >= int(cue_cfg["min_text_lines"])
            and coverage >= float(cue_cfg["min_text_coverage"])
        )

        return CueResult(
            backend=self.name,
            boundary_found=bool(boundary.found),
            boundary_quad=boundary.quad,
            boundary_quad_residual=boundary.quad_residual,
            boundary_rectangularity=boundary.rectangularity,
            text_lines=lines,
            text_line_count=text_line_count,
            coverage=float(coverage),
            curvature_mean=curvature_mean,
            curvature_abs_mean=curvature_abs_mean,
            curvature_sign_consistency=sign_consistency,
            text_line_residual=text_line_residual,
            horizontal_slope_mean_deg=horizontal_slope_mean_deg,
            vertical_strokes=strokes,
            vertical_stroke_count=len(strokes),
            vertical_stroke_straightness=stroke_straightness,
            vertical_stroke_mean_angle_deg=stroke_angle,
            ridges=[],
            cue_sufficiency=sufficiency,
        )
