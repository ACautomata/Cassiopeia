"""Page-boundary quad detection and planar (homography) rectification (T3).

Coordinate convention
---------------------
Images are RGB uint8 arrays ``(H, W, 3)``. Continuous image coordinates span
``[0, W] x [0, H]`` with pixel ``(c, r)`` centred at ``(c + 0.5, r + 0.5)``.
Quad corners are ordered TL, TR, BR, BL (clockwise in the y-down image frame).

Planar rectification maps the detected page-boundary quad onto the full output
raster rectangle (same pixel dimensions as the input raster).  With a
``--page-size`` override the PDF MediaBox is replaced by the PDF layer, while
the rectified raster keeps the input raster dimensions (no rescaling of the
geometry output; photometric/page-size handling happens elsewhere).  The warp is
a single ``cv2.warpPerspective`` resampling of the original raster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# Internal fallbacks mirror config.DEFAULT_CONFIG so the geometry module can be
# used standalone; the pipeline always passes the merged config sections.
BOUNDARY_DEFAULTS = {
    "border_ring_px": 4,
    "background_tolerance": 24,
    "border_uniformity_min": 0.85,
    "min_foreground_brightness_delta": 20.0,
    "min_page_area_fraction": 0.15,
    "max_page_area_fraction": 0.97,
    "min_convexity": 0.9,
    "quad_eps_start": 0.001,
    "quad_eps_end": 0.05,
    "quad_eps_steps": 60,
    "side_fit_band_px": 3.0,
    "side_fit_corner_fraction": 0.12,
    "edge_offset_px": 0.5,
    "max_quad_residual": 0.03,
}
GEOMETRY_DEFAULTS = {
    "interpolation": "linear",
    "min_rectangularity": 0.9,
    "rectangularity_residual_scale": 0.05,
}


@dataclass
class BoundaryDetection:
    """Result of page-boundary detection on one raster page."""

    found: bool
    quad: Optional[np.ndarray] = None  # (4, 2) float continuous coords TL,TR,BR,BL
    residual: Optional[float] = None  # normalized quad fit residual
    background_rgb: Optional[tuple] = None
    reason: str = "ok"
    refined: bool = False


@dataclass
class FlatRectification:
    """Rectified page image plus geometry diagnostics."""

    image: np.ndarray  # RGB uint8, same shape as input raster
    homography: np.ndarray  # 3x3 array-coordinate homography src -> dst
    rectangularity: float  # page-boundary rectangularity after rectification


class BoundarySettings:
    """Merged ``[boundary]`` configuration with built-in defaults."""

    @classmethod
    def from_config(cls, config=None) -> dict:
        merged = dict(BOUNDARY_DEFAULTS)
        section = (config or {}).get("boundary")
        if section:
            merged.update(section)
        return merged


class RectificationSettings:
    """Merged ``[geometry]`` configuration for planar rectification."""

    @classmethod
    def from_config(cls, config=None) -> dict:
        merged = dict(GEOMETRY_DEFAULTS)
        section = (config or {}).get("geometry")
        if section:
            merged.update(section)
        return merged


class PageQuad:
    """Four-corner page-boundary quad ordered TL, TR, BR, BL (clockwise, y down)."""

    def __init__(self, corners):
        self.corners = np.asarray(corners, dtype=float).reshape(4, 2)

    @classmethod
    def from_points(cls, points) -> "PageQuad":
        """Order four quad corners as TL, TR, BR, BL (clockwise, y down)."""
        pts = np.asarray(points, dtype=float).reshape(4, 2)
        centre = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
        pts = pts[np.argsort(angles)]
        signed_area = 0.5 * sum(
            pts[i, 0] * pts[(i + 1) % 4, 1] - pts[(i + 1) % 4, 0] * pts[i, 1]
            for i in range(4)
        )
        if signed_area < 0:
            pts = pts[::-1].copy()
        # Rotate the cyclic order so the top-left corner (smallest x + y) is first.
        start = int(np.argmin(pts[:, 0] + pts[:, 1]))
        return cls(np.roll(pts, -start, axis=0))

    def is_convex(self) -> bool:
        signs = []
        for i in range(4):
            a = self.corners[i]
            b = self.corners[(i + 1) % 4]
            c = self.corners[(i + 2) % 4]
            signs.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        return all(s > 0 for s in signs) or all(s < 0 for s in signs)

    def area(self) -> float:
        quad = self.corners
        return 0.5 * abs(
            sum(
                quad[i, 0] * quad[(i + 1) % 4, 1] - quad[(i + 1) % 4, 0] * quad[i, 1]
                for i in range(4)
            )
        )

    @classmethod
    def approximate(cls, hull: np.ndarray, cfg: dict) -> "PageQuad | None":
        """Approximate a convex hull by a 4-vertex polygon (pixel-index coordinates)."""
        perimeter = cv2.arcLength(hull, True)
        if perimeter <= 0:
            return None
        start = float(cfg["quad_eps_start"])
        end = float(cfg["quad_eps_end"])
        steps = max(2, int(cfg["quad_eps_steps"]))
        for factor in np.linspace(start, end, steps):
            approx = cv2.approxPolyDP(hull, float(factor) * perimeter, True)
            if len(approx) == 4:
                return cls(approx.reshape(4, 2).astype(float))
            if len(approx) < 4:
                break
        return None

    @classmethod
    def refine(
        cls, contour: np.ndarray, quad_cont: np.ndarray, cfg: dict
    ) -> "PageQuad | None":
        """Fit a line to each contour side and intersect them into refined corners.

        ``quad_cont`` and the returned corners are in continuous coordinates; the
        contour points are lifted from pixel indices to continuous coordinates.
        Returns ``None`` if any side has too few supporting contour points.
        """
        band = float(cfg["side_fit_band_px"])
        corner_fraction = float(cfg["side_fit_corner_fraction"])
        offset = float(cfg["edge_offset_px"])
        pts = contour.reshape(-1, 2).astype(float) + 0.5
        lines = []
        for k in range(4):
            a = quad_cont[k]
            b = quad_cont[(k + 1) % 4]
            direction = b - a
            length = float(np.linalg.norm(direction))
            if length <= 1e-6:
                return None
            direction = direction / length
            outward = np.array([direction[1], -direction[0]])  # outward for clockwise
            rel = pts - a
            along = rel @ direction
            dist = rel @ outward
            selected = (np.abs(dist) <= band) & (along >= corner_fraction * length) & (
                along <= (1.0 - corner_fraction) * length
            )
            side_pts = pts[selected]
            if len(side_pts) < 8:
                return None
            mean = side_pts.mean(axis=0)
            _, _, vt = np.linalg.svd(side_pts - mean)
            line_dir = vt[0]
            if line_dir @ direction < 0:
                line_dir = -line_dir
            normal = np.array([line_dir[1], -line_dir[0]])
            if normal @ outward < 0:
                normal = -normal
            # Contour points sit at boundary pixel centres (~0.5 px inside the
            # true hard edge for a rasterised page); offset the line outward.
            p0 = mean + normal * offset
            lines.append((p0, line_dir))
        try:
            corners = [
                cls._intersect_lines(
                    lines[(k - 1) % 4][0],
                    lines[(k - 1) % 4][1],
                    lines[k][0],
                    lines[k][1],
                )
                for k in range(4)
            ]
        except ValueError:
            return None
        return cls(np.asarray(corners, dtype=float))

    @staticmethod
    def _intersect_lines(p1, d1, p2, d2):
        """Intersect two lines given as point + direction."""
        matrix = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=float)
        rhs = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=float)
        det = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
        if abs(det) < 1e-12:
            raise ValueError("parallel side lines")
        t = np.linalg.solve(matrix, rhs)
        return p1 + t[0] * d1

    def residual(self, contour: np.ndarray) -> float:
        """RMS distance of contour points to the fitted quad, normalized by sqrt(area)."""
        pts = contour.reshape(-1, 2).astype(float) + 0.5
        best = np.full(len(pts), np.inf, dtype=float)
        for k in range(4):
            a = self.corners[k]
            b = self.corners[(k + 1) % 4]
            d = b - a
            l2 = float(d @ d)
            if l2 <= 0:
                continue
            t = np.clip(((pts - a) @ d) / l2, 0.0, 1.0)
            proj = a + t[:, None] * d[None, :]
            best = np.minimum(best, np.linalg.norm(pts - proj, axis=1))
        area = self.area()
        if area <= 0:
            return float("inf")
        return float(math.sqrt(float(np.mean(best**2))) / math.sqrt(area))


class PlanarHomography:
    """Exact float64 homography mapping four source points to four target points."""

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)

    @classmethod
    def from_points(cls, src, dst) -> "PlanarHomography":
        """Exact float64 homography mapping four points ``src`` -> four points ``dst``."""
        rows = []
        rhs = []
        for (u, v), (x, y) in zip(src, dst):
            rows.append([u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x])
            rhs.append(x)
            rows.append([0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y])
            rhs.append(y)
        try:
            h = np.linalg.solve(
                np.asarray(rows, dtype=float), np.asarray(rhs, dtype=float)
            )
        except np.linalg.LinAlgError as exc:
            raise ValueError("degenerate point configuration for homography") from exc
        return cls(
            np.array(
                [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=float
            )
        )


class PageBoundaryDetector:
    """Detects the page-boundary quad on a raster page."""

    def __init__(self, config=None):
        self.settings = BoundarySettings.from_config(config)

    def detect(self, rgb: np.ndarray) -> BoundaryDetection:
        """Detect the page-boundary quad on a raster page.

        ``config`` is the full merged config dict (``boundary`` section is read).
        Returns ``found=False`` with a diagnostic ``reason`` when there is no clear
        page boundary (blank/uniform image, content bleeding to every edge, non-
        uniform border, too small/large page area, non-convex shape or a poor quad
        fit).
        """
        cfg = self.settings
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            return BoundaryDetection(found=False, reason="unsupported_image")
        height, width = rgb.shape[:2]
        if height < 16 or width < 16:
            return BoundaryDetection(found=False, reason="image_too_small")
        ring_px = max(1, int(cfg["border_ring_px"]))
        ring_px = min(ring_px, height // 2, width // 2)
        img16 = rgb[:, :, :3].astype(np.int16)
        ring = np.concatenate(
            [
                img16[:ring_px, :, :].reshape(-1, 3),
                img16[-ring_px:, :, :].reshape(-1, 3),
                img16[:, :ring_px, :].reshape(-1, 3),
                img16[:, -ring_px:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg = np.median(ring, axis=0)
        tol = int(cfg["background_tolerance"])
        uniformity = float(np.mean(np.max(np.abs(ring - bg), axis=1) <= tol))
        if uniformity < float(cfg["border_uniformity_min"]):
            return BoundaryDetection(found=False, reason="background_not_uniform")

        mask = (np.max(np.abs(img16 - bg[None, None, :]), axis=2) > tol).astype(np.uint8)
        foreground_count = int(mask.sum())
        if foreground_count == 0:
            return BoundaryDetection(found=False, reason="no_foreground")
        # The page sits on the (dark) canvas background and is brighter than it.
        # This rejects borderless pages whose content blocks are darker than the
        # page paper estimated as the image border (e.g. a full-bleed photo region).
        gray = rgb[:, :, :3].astype(np.float32).mean(axis=2)
        foreground_gray = float(gray[mask > 0].mean())
        background_gray = float(np.mean(bg))
        if foreground_gray - background_gray < float(cfg["min_foreground_brightness_delta"]):
            return BoundaryDetection(found=False, reason="foreground_not_brighter_than_background")
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return BoundaryDetection(found=False, reason="no_foreground")
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        area_fraction = area / float(width * height)
        if area_fraction < float(cfg["min_page_area_fraction"]):
            return BoundaryDetection(found=False, reason="page_area_too_small")
        if area_fraction > float(cfg["max_page_area_fraction"]):
            return BoundaryDetection(found=False, reason="page_area_too_large")
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0 or area / hull_area < float(cfg["min_convexity"]):
            return BoundaryDetection(found=False, reason="boundary_not_convex")

        approx = PageQuad.approximate(hull, cfg)
        if approx is None:
            return BoundaryDetection(found=False, reason="no_quad_approximation")
        # Pixel-index hull contour -> continuous coordinates.
        quad_init = PageQuad.from_points(approx.corners + 0.5)
        if not quad_init.is_convex():
            return BoundaryDetection(found=False, reason="quad_not_convex")
        refined = PageQuad.refine(contour, quad_init.corners, cfg)
        if refined is not None:
            quad = PageQuad.from_points(refined.corners)
            if not quad.is_convex():
                refined = None
        if refined is None:
            quad = quad_init
            was_refined = False
        else:
            was_refined = True
        residual = quad.residual(contour)
        if not math.isfinite(residual) or residual > float(cfg["max_quad_residual"]):
            return BoundaryDetection(
                found=False,
                residual=residual,
                background_rgb=tuple(float(v) for v in bg),
                reason="quad_residual_too_high",
            )
        return BoundaryDetection(
            found=True,
            quad=quad.corners,
            residual=residual,
            background_rgb=tuple(float(v) for v in bg),
            reason="ok",
            refined=was_refined,
        )


class PageRectangularityMeasurer:
    """Measures how rectangular the page boundary is in an already-rectified page."""

    def __init__(self, config=None):
        self.boundary_settings = BoundarySettings.from_config(config)
        self.rectification_settings = RectificationSettings.from_config(config)

    def measure(self, rgb: np.ndarray, background_rgb) -> float:
        """Measure how rectangular the page boundary is in an already-rectified page.

        Pixels close to the known input canvas background are treated as outside the
        page.  The largest page component is scored by how much of the output frame
        it fills, how well it fills its bounding box/solidity, and how well its
        boundary fits a four-corner quad.  A correctly rectified flat page filling
        the frame scores ~1.0; leftover background wedges, rotated boundaries or
        curved boundaries score lower.
        """
        boundary_cfg = self.boundary_settings
        geometry_cfg = self.rectification_settings
        height, width = rgb.shape[:2]
        bg = np.asarray(background_rgb, dtype=float).reshape(1, 1, 3)
        tol = int(boundary_cfg["background_tolerance"])
        diff = np.max(np.abs(rgb[:, :, :3].astype(np.int16) - bg.astype(np.int16)), axis=2)
        mask = (diff > tol).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if num <= 1:
            return 0.0
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        component = (labels == index).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return 0.0
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area <= 0:
            return 0.0
        _, _, w, h = cv2.boundingRect(contour)
        bbox_fill = area / float(w * h) if w * h > 0 else 0.0
        frame_fill = area / float(width * height)
        hull = cv2.convexHull(contour)
        quad = PageQuad.approximate(hull, boundary_cfg)
        if quad is None:
            quad_quality = 0.0
        else:
            quad_cont = PageQuad.from_points(quad.corners + 0.5)
            residual = quad_cont.residual(contour)
            scale = max(float(geometry_cfg["rectangularity_residual_scale"]), 1e-6)
            quad_quality = math.exp(-residual / scale) if math.isfinite(residual) else 0.0
        return float(frame_fill * bbox_fill * quad_quality)


class FlatRectifier:
    """Warps a detected page quad onto the output raster rectangle in one resample."""

    def __init__(self, config=None):
        self.settings = RectificationSettings.from_config(config)
        self.config = config

    def rectify(
        self,
        rgb: np.ndarray,
        boundary: BoundaryDetection,
        out_size: Optional[tuple] = None,
    ) -> FlatRectification:
        """Warp the detected page quad to the output raster rectangle in one resample.

        Output raster dimensions default to the input raster dimensions; the
        homography only changes geometry.  Uses one ``cv2.warpPerspective`` call
        with bilinear (or configured cubic) interpolation and edge replication.
        """
        if not boundary.found or boundary.quad is None:
            raise ValueError("cannot rectify a page without a detected boundary")
        geometry_cfg = self.settings
        height, width = rgb.shape[:2]
        out_w, out_h = (int(out_size[0]), int(out_size[1])) if out_size else (width, height)
        quad = PageQuad.from_points(boundary.quad)
        # Continuous coords: quad -> output rectangle [0,out_w]x[0,out_h].
        # OpenCV warps in pixel-index coordinates (pixel centre at integer), so
        # subtract 0.5 from both sides; the matrix maps src array -> dst array.
        src = quad.corners - 0.5
        dst = np.array(
            [[0.0, 0.0], [out_w, 0.0], [out_w, out_h], [0.0, out_h]], dtype=float
        ) - 0.5
        matrix = PlanarHomography.from_points(src, dst).matrix
        interpolation = str(geometry_cfg.get("interpolation", "linear")).lower()
        if interpolation == "cubic":
            flags = cv2.INTER_CUBIC
        else:
            flags = cv2.INTER_LINEAR
        warped = cv2.warpPerspective(
            np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8),
            matrix,
            (out_w, out_h),
            flags=flags,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if boundary.background_rgb is None:
            rectangularity = 1.0
        else:
            rectangularity = PageRectangularityMeasurer(self.config).measure(
                warped, boundary.background_rgb
            )
        return FlatRectification(image=warped, homography=matrix, rectangularity=rectangularity)
