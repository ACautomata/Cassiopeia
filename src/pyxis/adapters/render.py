"""OpenCV page renderer: rebuild final page and preview from original + plan."""

from __future__ import annotations

import cv2
import numpy as np

from pyxis.adapters.crease import CreaseSampling
from pyxis.adapters.photometric import PhotometricOpRenderer
from pyxis.adapters.unroll import UnrollSampling
from pyxis.core.plan import GeometryOp, PhotometricOp, RestorationPlan


class Cv2PageRenderer:
    """Render page previews and final pages from the original page and plan."""

    def __init__(self, preview_size: int = 64, photometric_config=None):
        self.preview_size = int(preview_size)
        self.photometric_config = photometric_config
        self._photometric_renderer = PhotometricOpRenderer()

    @staticmethod
    def _apply_homography(matrix: np.ndarray, map_x: np.ndarray, map_y: np.ndarray):
        den = matrix[2, 0] * map_x + matrix[2, 1] * map_y + matrix[2, 2]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        x = (matrix[0, 0] * map_x + matrix[0, 1] * map_y + matrix[0, 2]) / den
        y = (matrix[1, 0] * map_x + matrix[1, 1] * map_y + matrix[1, 2]) / den
        return x, y

    def _render_geometry(self, page: np.ndarray, geometry_ops) -> np.ndarray:
        if not geometry_ops:
            return page
        height, width = page.shape[:2]

        # Pure-homography plans keep the direct warpPerspective path.
        if all(op.kind == "homography" for op in geometry_ops):
            matrix = None
            for op in geometry_ops:
                m = op.as_matrix()
                matrix = m if matrix is None else m @ matrix
            return cv2.warpPerspective(
                page,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        # Mixed / curved plans: compose every geometry op into one sampling
        # map from the final output frame back to the original page, then
        # resample the original exactly once.
        map_x, map_y = np.meshgrid(
            np.arange(width, dtype=np.float64),
            np.arange(height, dtype=np.float64),
        )
        for op in reversed(geometry_ops):
            if op.kind == "homography":
                try:
                    inv = np.linalg.inv(op.as_matrix())
                except np.linalg.LinAlgError as exc:
                    raise ValueError("singular homography in restoration plan") from exc
                map_x, map_y = self._apply_homography(inv, map_x, map_y)
            elif op.kind == "unroll":
                sampling = UnrollSampling.from_op(op)
                map_x, map_y = sampling.index_map(map_x, map_y)
            elif op.kind == "crease":
                sampling = CreaseSampling.from_op(op)
                map_x, map_y = sampling.index_map(map_x, map_y)
            else:
                raise ValueError(f"unknown geometry op kind {op.kind!r}")
        return cv2.remap(
            page,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def render(self, original: np.ndarray, plan: RestorationPlan) -> np.ndarray:
        page = np.ascontiguousarray(np.asarray(original)[:, :, :3], dtype=np.uint8)
        pending_geometry = []
        for op in plan.ops:
            if isinstance(op, GeometryOp):
                pending_geometry.append(op)
            elif isinstance(op, PhotometricOp):
                page = self._render_geometry(page, pending_geometry)
                pending_geometry = []
                page = self._photometric_renderer.apply(
                    page, op, self.photometric_config
                )
            else:
                raise NotImplementedError(f"unsupported plan op {op!r}")
        return self._render_geometry(page, pending_geometry)

    def preview(self, page: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            np.asarray(page)[:, :, :3],
            (self.preview_size, self.preview_size),
            interpolation=cv2.INTER_AREA,
        )
        return (resized.astype(np.float32) / 255.0).astype(np.float32)
