"""Synthetic deformation families (seam B, T2).

Pure geometry + rendering for the six synthetic deformation families. No PDF
I/O lives here so later tickets can import the deformation maps and truth
fields directly.

Coordinate conventions
----------------------
* Coordinates are continuous pixel coordinates on a canvas of extent
  ``[0, W] x [0, H]`` (origin top-left, x right, y down). Pixel ``(i, j)``
  covers ``[i, i + 1] x [j, j + 1]`` and its centre is ``(i + 0.5, j + 0.5)``.
* ``forward(u, v)`` maps a flat source point to deformed canvas coordinates.
  ``inverse(x, y)`` is the rendering map (canvas -> source).
* Deformed images are rendered with a single inverse warp (bilinear sampling
  of the flat source at ``inverse(pixel_centre)``) over a dark-gray canvas.
* Truth fields sample ``forward`` on a regular grid over the source extent
  ``[0, W] x [0, H]`` (grid coordinates are listed explicitly in
  ``deformation_field["grid_u"]`` / ``["grid_v"]``).

Family summary
--------------
``similarity``
    ``x = s R(theta) (p - c) + c + t`` (analytic inverse).
``homography``
    3x3 projective map (solved in float64 from four source corners to a
    convex quad inside the canvas).
``cylinder``
    Circular generalized cylinder, vertical rulings, perspective camera:
    ``X3(s) = R sin(s/R)``, ``Z3(s) = R (1 - cos(s/R))`` with
    ``s = u - W/2``; ``P3 = (X3, v - H/2, Z3)``; perspective projection from
    a camera at distance ``D = depth_ratio * W`` along -z, focal ``scale*D``,
    then translated so the projected page is centred in the canvas.
``general_developable``
    S-shaped generalized cylinder with vertical rulings: heading
    ``theta(s) = A sin(2 pi s / Lambda)``; the cross-section is integrated
    analytically via the Jacobi-Anger series, same perspective as cylinder.
``cone``
    Cone with flat unrolled apex below the page, ``phi = psi / sin(alpha)``,
    orthographic projection with uniform image scale ``k``:
    ``x = A_img_x + k r sin(alpha) sin(phi)``,
    ``y = A_img_y - k r sin(alpha) cos(phi)`` (exact analytic inverse).
``crease``
    Two piecewise-circular cross-section pieces joined at a vertical crease
    ``u_c``: heading slope (curvature) ``+k0`` on the left and ``-k0`` on the
    right, with a heading jump ``delta`` at ``u_c`` (visible kink). Same
    perspective as cylinder, plus a dark shading band at the image crease
    column (rendered image only; the flat source is unshaded).
"""

from __future__ import annotations

import math
from typing import Protocol

import cv2
import numpy as np
from scipy.special import jv

from cassiopeia.geom.homography import PageQuad, PlanarHomography

FAMILIES = (
    "similarity",
    "homography",
    "cylinder",
    "cone",
    "general_developable",
    "crease",
)

BACKGROUND_RGB = (32, 32, 32)
CANVAS_DPI = 300.0
FIELD_STEP = 40
PAGE_MARGIN_PX = 12.0

_CURVED_FAMILIES = ("cylinder", "cone", "general_developable", "crease")


class DeformationMap(Protocol):
    """Forward/inverse map, 3D embedding and shading of one deformation family."""

    def forward(self, u, v):
        ...

    def inverse(self, x, y):
        ...

    def embedding(self, u, v):
        ...

    def shade(self, image, page_mask):
        ...


class CrossSection(Protocol):
    """Cross-section curve of a ruling surface: ``s -> (X, Z)``."""

    def evaluate(self, s):
        ...


class CylinderCrossSection:
    """Circular generalized-cylinder cross section with vertical rulings."""

    def __init__(self, radius):
        self.radius = float(radius)

    def evaluate(self, s):
        R = self.radius
        return R * np.sin(s / R), R * (1.0 - np.cos(s / R))


class DevelopableCrossSection:
    """S-shaped generalized-cylinder cross section (Jacobi-Anger series)."""

    def __init__(self, amplitude_deg, wavelength_ratio, width):
        amplitude = math.radians(float(amplitude_deg))
        wavelength = float(wavelength_ratio) * float(width)
        omega = 2.0 * math.pi / wavelength

        self._cos_terms = []
        for m in range(1, 16):
            coeff = 2.0 * float(jv(2 * m, amplitude)) / (2 * m * omega)
            self._cos_terms.append((2 * m * omega, coeff))
        self._sin_terms = []
        for m in range(0, 16):
            k = 2 * m + 1
            coeff = 2.0 * float(jv(k, amplitude)) / (k * omega)
            self._sin_terms.append((k * omega, coeff))
        self._j0 = float(jv(0, amplitude))

    def evaluate(self, s):
        s = np.asarray(s, dtype=float)
        X = self._j0 * s
        for freq, coeff in self._cos_terms:
            X = X + coeff * np.sin(freq * s)
        Z = np.zeros_like(s)
        for freq, coeff in self._sin_terms:
            Z = Z + coeff * (1.0 - np.cos(freq * s))
        return X, Z


class CreaseCrossSection:
    """Two piecewise-circular cross-section pieces joined at a vertical crease."""

    def __init__(self, params, width):
        width = float(width)
        u_c = float(params["crease_u_ratio"]) * width
        self._s_c = u_c - width / 2.0
        self._k0 = 1.0 / (float(params["curvature_radius_ratio"]) * width)
        delta = math.radians(float(params["jump_deg"]))
        tilt = math.radians(float(params["tilt_deg"]))
        L_left = u_c
        self._a_L = tilt + self._k0 * L_left / 2.0
        self._a_R = self._a_L + delta

    def evaluate(self, s):
        s = np.asarray(s, dtype=float)
        d = s - self._s_c
        d_left = np.minimum(d, 0.0)
        d_right = np.maximum(d, 0.0)
        theta_l = self._a_L + self._k0 * d_left
        theta_r = self._a_R - self._k0 * d_right
        X_l = (np.sin(theta_l) - math.sin(self._a_L)) / self._k0
        Z_l = (math.cos(self._a_L) - np.cos(theta_l)) / self._k0
        X_r = (np.sin(self._a_R) - np.sin(theta_r)) / self._k0
        Z_r = (np.cos(theta_r) - math.cos(self._a_R)) / self._k0
        return np.where(d <= 0.0, X_l, X_r), np.where(d <= 0.0, Z_l, Z_r)


class CreaseShading:
    """Dark shading band at the image crease column (rendered image only)."""

    def __init__(self, params):
        self._strength = float(params["shading_strength"])
        self._sigma = float(params["shading_sigma_px"])

    def shade(self, image, page_mask, width, tx):
        # X3(s_c) = 0 so the image crease column is at x = tx.
        xs = np.arange(width, dtype=float) + 0.5
        factor = 1.0 - self._strength * np.exp(
            -((xs - tx) ** 2) / (2.0 * self._sigma * self._sigma)
        )
        factor = factor.astype(np.float32)
        shaded = np.clip(
            image.astype(np.float32) * factor[None, :, None], 0, 255
        ).astype(np.uint8)
        return np.where(page_mask[:, :, None], shaded, image)


class RulingLut:
    """Dense lookup table of projected x(s) for the inverse map (x -> s)."""

    def __init__(self, cross_section, depth, width):
        self._s_lut = np.linspace(-width / 2.0, width / 2.0, 8193)
        X, Z = cross_section.evaluate(self._s_lut)
        self._x_lut = depth * X / (depth + Z)
        if np.any(np.diff(self._x_lut) <= 0):
            raise ValueError("projected x(s) is not strictly increasing")
        self._slope_l = (self._x_lut[1] - self._x_lut[0]) / (
            self._s_lut[1] - self._s_lut[0]
        )
        self._slope_r = (self._x_lut[-1] - self._x_lut[-2]) / (
            self._s_lut[-1] - self._s_lut[-2]
        )

    def s_from_x(self, x_raw):
        s = np.interp(x_raw, self._x_lut, self._s_lut)
        # np.interp clamps outside the projected x range; extrapolate linearly
        # instead so canvas points beside the page map outside the source.
        left = x_raw < self._x_lut[0]
        right = x_raw > self._x_lut[-1]
        s = np.where(
            left, self._s_lut[0] + (x_raw - self._x_lut[0]) / self._slope_l, s
        )
        s = np.where(
            right, self._s_lut[-1] + (x_raw - self._x_lut[-1]) / self._slope_r, s
        )
        return s


class SimilarityDeformation:
    """Similarity deformation: scale, rotation and translation."""

    def __init__(self, params, width, height):
        self.s = float(params["scale"])
        self.theta = math.radians(float(params["theta_deg"]))
        self.tx = float(params["tx"])
        self.ty = float(params["ty"])
        self.cx = width / 2.0
        self.cy = height / 2.0
        self.cos = math.cos(self.theta)
        self.sin = math.sin(self.theta)

    def forward(self, u, v):
        dx = u - self.cx
        dy = v - self.cy
        x = self.cx + self.s * (self.cos * dx - self.sin * dy) + self.tx
        y = self.cy + self.s * (self.sin * dx + self.cos * dy) + self.ty
        return x, y

    def inverse(self, x, y):
        qx = (x - self.cx - self.tx) / self.s
        qy = (y - self.cy - self.ty) / self.s
        u = self.cx + self.cos * qx + self.sin * qy
        v = self.cy - self.sin * qx + self.cos * qy
        return u, v

    def embedding(self, u, v):
        raise NotImplementedError("similarity has no 3D surface embedding")

    def shade(self, image, page_mask):
        return image


class HomographyDeformation:
    """Homography deformation: 3x3 projective map."""

    def __init__(self, params, width, height):
        self.H = np.asarray(params["matrix"], dtype=float)
        self.Hinv = np.linalg.inv(self.H)

    def _apply(self, M, a, b):
        w = M[2, 0] * a + M[2, 1] * b + M[2, 2]
        x = (M[0, 0] * a + M[0, 1] * b + M[0, 2]) / w
        y = (M[1, 0] * a + M[1, 1] * b + M[1, 2]) / w
        return x, y

    def forward(self, u, v):
        return self._apply(self.H, u, v)

    def inverse(self, x, y):
        return self._apply(self.Hinv, x, y)

    def embedding(self, u, v):
        raise NotImplementedError("homography has no 3D surface embedding")

    def shade(self, image, page_mask):
        return image


class RulingSurfaceDeformation:
    """Vertical-ruling developable surface with perspective camera."""

    def __init__(self, params, width, height, cross_section, shading=None):
        self.width = width
        self.height = height
        self.cross_section = cross_section
        self.D = float(params["depth_ratio"]) * width
        self.scale = float(params["scale"])
        self.tx = float(params["tx"])
        self.ty = float(params["ty"])
        self._lut = RulingLut(cross_section, self.D, width)
        self._shading = shading

    def forward(self, u, v):
        s = u - self.width / 2.0
        X, Z = self.cross_section.evaluate(s)
        den = self.D + Z
        x = self.tx + self.scale * self.D * X / den
        y = self.ty + self.scale * self.D * (v - self.height / 2.0) / den
        return x, y

    def inverse(self, x, y):
        x_raw = (x - self.tx) / self.scale
        s = self._lut.s_from_x(x_raw)
        X, Z = self.cross_section.evaluate(s)
        den = self.D + Z
        u = s + self.width / 2.0
        v = self.height / 2.0 + (y - self.ty) * den / (self.scale * self.D)
        return u, v

    def embedding(self, u, v):
        s = u - self.width / 2.0
        X, Z = self.cross_section.evaluate(s)
        return X, v - self.height / 2.0, Z

    def shade(self, image, page_mask):
        if self._shading is None:
            return image
        return self._shading.shade(image, page_mask, self.width, self.tx)


class ConeDeformation:
    """Cone deformation: orthographic projection with analytic inverse."""

    def __init__(self, params, width, height):
        self.sin_alpha = float(params["sin_alpha"])
        self.cos_alpha = math.sqrt(max(0.0, 1.0 - self.sin_alpha * self.sin_alpha))
        self.afx = float(params["apex_flat_x"])
        self.afy = float(params["apex_flat_y"])
        self.k = float(params["k"])
        self.aix = float(params["apex_img_x"])
        self.aiy = float(params["apex_img_y"])

    def forward(self, u, v):
        dx = u - self.afx
        dy = v - self.afy
        r = np.hypot(dx, dy)
        psi = np.arctan2(dx, -dy)
        phi = psi / self.sin_alpha
        rho = self.k * r * self.sin_alpha
        x = self.aix + rho * np.sin(phi)
        y = self.aiy - rho * np.cos(phi)
        return x, y

    def inverse(self, x, y):
        dx = x - self.aix
        dy = y - self.aiy
        rho = np.hypot(dx, dy)
        phi = np.arctan2(dx, -dy)
        psi = phi * self.sin_alpha
        r = rho / (self.k * self.sin_alpha)
        u = self.afx + r * np.sin(psi)
        v = self.afy - r * np.cos(psi)
        return u, v

    def embedding(self, u, v):
        dx = u - self.afx
        dy = v - self.afy
        r = np.hypot(dx, dy)
        psi = np.arctan2(dx, -dy)
        phi = psi / self.sin_alpha
        X = r * self.sin_alpha * np.sin(phi)
        Y = -r * self.sin_alpha * np.cos(phi)
        Z = r * self.cos_alpha
        return X, Y, Z

    def shade(self, image, page_mask):
        return image


class ProjectionFitter:
    """Computes image scale/translation so a projected page fits the canvas."""

    @classmethod
    def fit(cls, params, width, height, cross_section, focal):
        margin = PAGE_MARGIN_PX
        fill = float(params["fill"])
        u_boundary = np.concatenate(
            [
                np.linspace(0.0, float(width), 2049),
                np.linspace(0.0, float(width), 2049),
                np.zeros(257),
                np.full(257, float(width)),
            ]
        )
        v_boundary = np.concatenate(
            [
                np.zeros(2049),
                np.full(2049, float(height)),
                np.linspace(0.0, float(height), 257),
                np.linspace(0.0, float(height), 257),
            ]
        )
        s = u_boundary - width / 2.0
        X, Z = cross_section.evaluate(s)
        den = params["depth_ratio"] * width + Z
        x_raw = focal * X / den
        y_raw = focal * (v_boundary - height / 2.0) / den
        xmin, xmax = float(x_raw.min()), float(x_raw.max())
        ymin, ymax = float(y_raw.min()), float(y_raw.max())
        avail_w = width - 2.0 * margin
        avail_h = height - 2.0 * margin
        scale = fill * min(avail_w / (xmax - xmin), avail_h / (ymax - ymin))
        tx = width / 2.0 - scale * (xmin + xmax) / 2.0
        ty = height / 2.0 - scale * (ymin + ymax) / 2.0
        params["scale"] = float(scale)
        params["tx"] = float(tx)
        params["ty"] = float(ty)
        return params


class DeformationSampler:
    """Samples JSON-serializable deformation parameters for a family."""

    def sample(self, family, rng, width, height):
        """Sample JSON-serializable deformation parameters for `family`.

        ``rng`` is a ``numpy.random.Generator`` or an integer seed (converted to
        ``numpy.random.default_rng(seed)``). Sampling consumes the generator in a
        fixed order, so identical seeds give identical parameters.
        """
        if family not in FAMILIES:
            raise ValueError(f"unknown deformation family {family!r}")
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid canvas size {width}x{height}")
        if isinstance(rng, (int, np.integer)):
            rng = np.random.default_rng(int(rng))
        sampler = self._sampler_for(family)
        return sampler(rng, float(width), float(height))

    def _sampler_for(self, family):
        samplers = {
            "similarity": self._sample_similarity,
            "homography": self._sample_homography,
            "cylinder": self._sample_cylinder,
            "cone": self._sample_cone,
            "general_developable": self._sample_general_developable,
            "crease": self._sample_crease,
        }
        return samplers[family]

    def _sample_similarity(self, rng, width, height):
        s = float(rng.uniform(0.80, 0.86))
        theta_deg = float(rng.uniform(-4.5, 4.5))
        theta = math.radians(theta_deg)
        hx = s * (
            0.5 * width * abs(math.cos(theta)) + 0.5 * height * abs(math.sin(theta))
        )
        hy = s * (
            0.5 * width * abs(math.sin(theta)) + 0.5 * height * abs(math.cos(theta))
        )
        margin = 6.0
        tx_lim = max(0.0, width / 2.0 - hx - margin)
        ty_lim = max(0.0, height / 2.0 - hy - margin)
        tx = float(rng.uniform(-tx_lim, tx_lim)) if tx_lim > 0 else 0.0
        ty = float(rng.uniform(-ty_lim, ty_lim)) if ty_lim > 0 else 0.0
        return {"scale": s, "theta_deg": theta_deg, "tx": tx, "ty": ty}

    def _sample_homography(self, rng, width, height):
        mx, my = 0.09 * width, 0.07 * height
        px, py = 0.045 * width, 0.035 * height
        base = [
            (mx, my),
            (width - mx, my),
            (width - mx, height - my),
            (mx, height - my),
        ]
        while True:
            quad = [
                [
                    float(bx + rng.uniform(-px, px)),
                    float(by + rng.uniform(-py, py)),
                ]
                for bx, by in base
            ]
            if PageQuad(quad).is_convex():
                break
        src = [
            [0.0, 0.0],
            [float(width), 0.0],
            [float(width), float(height)],
            [0.0, float(height)],
        ]
        matrix = PlanarHomography.from_points(src, quad).matrix
        return {"quad": quad, "matrix": matrix.tolist()}

    def _sample_cylinder(self, rng, width, height):
        params = {
            "radius_ratio": float(rng.uniform(0.95, 1.25)),
            "depth_ratio": float(rng.uniform(2.0, 2.6)),
            "fill": float(rng.uniform(0.93, 1.0)),
        }
        R = params["radius_ratio"] * width
        D = params["depth_ratio"] * width
        cross_section = CylinderCrossSection(R)
        return ProjectionFitter.fit(params, width, height, cross_section, focal=D)

    def _sample_general_developable(self, rng, width, height):
        params = {
            "amplitude_deg": float(rng.uniform(18.0, 25.0)),
            "wavelength_ratio": float(rng.uniform(1.1, 1.4)),
            "depth_ratio": float(rng.uniform(2.0, 2.6)),
            "fill": float(rng.uniform(0.93, 1.0)),
        }
        D = params["depth_ratio"] * width
        cross_section = DevelopableCrossSection(
            params["amplitude_deg"], params["wavelength_ratio"], width
        )
        return ProjectionFitter.fit(params, width, height, cross_section, focal=D)

    def _sample_crease(self, rng, width, height):
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        params = {
            "crease_u_ratio": float(rng.uniform(0.44, 0.56)),
            "curvature_radius_ratio": float(rng.uniform(1.1, 1.6)),
            "jump_deg": float(sign * rng.uniform(10.0, 15.0)),
            "tilt_deg": float(rng.uniform(-5.0, 5.0)),
            "depth_ratio": float(rng.uniform(2.0, 2.6)),
            "fill": float(rng.uniform(0.93, 1.0)),
            "shading_strength": 0.35,
            "shading_sigma_px": 3.0,
        }
        D = params["depth_ratio"] * width
        cross_section = CreaseCrossSection(params, width)
        return ProjectionFitter.fit(params, width, height, cross_section, focal=D)

    def _sample_cone(self, rng, width, height):
        sin_alpha = float(rng.uniform(0.68, 0.78))
        apex_y_ratio = float(rng.uniform(1.10, 1.25))
        apex_x_offset = float(rng.uniform(-0.08, 0.08))
        fill = float(rng.uniform(0.93, 1.0))
        afx = width / 2.0 + apex_x_offset * width
        afy = apex_y_ratio * height

        # Dense samples of the source page boundary, mapped with k = 1 around
        # an image apex at the origin.
        u_b = np.concatenate(
            [
                np.linspace(0.0, float(width), 1025),
                np.linspace(0.0, float(width), 1025),
                np.zeros(129),
                np.full(129, float(width)),
            ]
        )
        v_b = np.concatenate(
            [
                np.zeros(1025),
                np.full(1025, float(height)),
                np.linspace(0.0, float(height), 129),
                np.linspace(0.0, float(height), 129),
            ]
        )
        dx = u_b - afx
        dy = v_b - afy
        r = np.hypot(dx, dy)
        psi = np.arctan2(dx, -dy)
        phi = psi / sin_alpha
        rho = r * sin_alpha
        x_raw = rho * np.sin(phi)
        y_raw = -rho * np.cos(phi)
        xmin, xmax = float(x_raw.min()), float(x_raw.max())
        ymin, ymax = float(y_raw.min()), float(y_raw.max())
        margin = PAGE_MARGIN_PX
        avail_w = width - 2.0 * margin
        avail_h = height - 2.0 * margin
        k = fill * min(avail_w / (xmax - xmin), avail_h / (ymax - ymin))
        aix = width / 2.0 - k * (xmin + xmax) / 2.0
        aiy = height / 2.0 - k * (ymin + ymax) / 2.0
        return {
            "sin_alpha": sin_alpha,
            "apex_flat_x": float(afx),
            "apex_flat_y": float(afy),
            "k": float(k),
            "apex_img_x": float(aix),
            "apex_img_y": float(aiy),
            "fill": fill,
        }


class Deformation:
    """A compiled deformation: forward/inverse maps, embedding, renderer, field."""

    def __init__(self, family, params, width, height):
        if family not in FAMILIES:
            raise ValueError(f"unknown deformation family {family!r}")
        self.family = family
        self.params = dict(params)
        self.width = int(width)
        self.height = int(height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"invalid canvas size {width}x{height}")
        self._impl = self._compile_map(family, self.params, self.width, self.height)

    @staticmethod
    def _compile_map(family, params, width, height):
        if family == "similarity":
            return SimilarityDeformation(params, width, height)
        if family == "homography":
            return HomographyDeformation(params, width, height)
        if family == "cylinder":
            R = float(params["radius_ratio"]) * width
            return RulingSurfaceDeformation(
                params, width, height, CylinderCrossSection(R)
            )
        if family == "general_developable":
            cross_section = DevelopableCrossSection(
                params["amplitude_deg"], params["wavelength_ratio"], width
            )
            return RulingSurfaceDeformation(params, width, height, cross_section)
        if family == "crease":
            cross_section = CreaseCrossSection(params, width)
            return RulingSurfaceDeformation(
                params, width, height, cross_section, shading=CreaseShading(params)
            )
        if family == "cone":
            return ConeDeformation(params, width, height)
        raise ValueError(f"unknown deformation family {family!r}")

    def forward(self, u, v):
        u_arr, v_arr = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        return self._impl.forward(u_arr, v_arr)

    def inverse(self, x, y):
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        )
        return self._impl.inverse(x_arr, y_arr)

    def embedding(self, u, v):
        """3D surface embedding: isometric to the flat source; K = 0."""
        u_arr, v_arr = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        return self._impl.embedding(u_arr, v_arr)

    def render(self, source_rgb):
        """Render the flat source page (RGB uint8) through this deformation."""
        source = np.asarray(source_rgb)
        if source.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"source image must be {self.width}x{self.height}, got "
                f"{source.shape[1]}x{source.shape[0]}"
            )
        if source.ndim == 2:
            source = np.repeat(source[:, :, None], 3, axis=2)
        source = np.ascontiguousarray(source[:, :, :3], dtype=np.uint8)

        width, height = self.width, self.height
        xs = np.arange(width, dtype=float) + 0.5
        ys = np.arange(height, dtype=float) + 0.5
        X, Y = np.meshgrid(xs, ys)
        U, V = self.inverse(X, Y)
        page_mask = (
            (U >= 0.0) & (U <= width) & (V >= 0.0) & (V <= height)
        )
        map_x = np.clip(U - 0.5, -1.0, float(width)).astype(np.float32)
        map_y = np.clip(V - 0.5, -1.0, float(height)).astype(np.float32)
        warped = cv2.remap(
            source,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[:, :] = np.asarray(BACKGROUND_RGB, dtype=np.uint8)
        out[page_mask] = warped[page_mask]
        return self._impl.shade(out, page_mask)

    def field(self, step=FIELD_STEP):
        """Truth deformation field: forward map sampled on a source grid."""
        step = int(step)
        if step <= 0:
            raise ValueError("field step must be positive")
        us = list(range(0, self.width + 1, step))
        if us[-1] != self.width:
            us.append(self.width)
        vs = list(range(0, self.height + 1, step))
        if vs[-1] != self.height:
            vs.append(self.height)
        U, V = np.meshgrid(np.asarray(us, dtype=float), np.asarray(vs, dtype=float))
        X, Y = self.forward(U, V)
        return {
            "step": step,
            "grid_u": [float(u) for u in us],
            "grid_v": [float(v) for v in vs],
            "grid_x": np.round(X, 4).tolist(),
            "grid_y": np.round(Y, 4).tolist(),
        }
