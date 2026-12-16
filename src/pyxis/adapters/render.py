"""OpenCV page renderer: rebuild final page and preview from original + plan."""

from __future__ import annotations

import cv2
import numpy as np

from pyxis.adapters.photometric import apply_photometric_op
from pyxis.core.plan import GeometryOp, PhotometricOp, RestorationPlan


class Cv2PageRenderer:
    def __init__(self, preview_size: int = 64, photometric_config=None):
        self.preview_size = int(preview_size)
        self.photometric_config = photometric_config

    def render(self, original: np.ndarray, plan: RestorationPlan) -> np.ndarray:
        page = np.ascontiguousarray(np.asarray(original)[:, :, :3], dtype=np.uint8)
        matrix = None

        def flush_geometry(image):
            if matrix is None:
                return image
            height, width = image.shape[:2]
            return cv2.warpPerspective(
                image,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        for op in plan.ops:
            if isinstance(op, GeometryOp):
                m = op.as_matrix()
                matrix = m if matrix is None else m @ matrix
            elif isinstance(op, PhotometricOp):
                page = flush_geometry(page)
                matrix = None
                page = apply_photometric_op(page, op, self.photometric_config)
            else:
                raise NotImplementedError(f"unsupported plan op {op!r}")
        return flush_geometry(page)

    def preview(self, page: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            np.asarray(page)[:, :, :3],
            (self.preview_size, self.preview_size),
            interpolation=cv2.INTER_AREA,
        )
        return (resized.astype(np.float32) / 255.0).astype(np.float32)
