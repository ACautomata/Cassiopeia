"""OpenCV page renderer: rebuild final page and preview from original + plan."""

from __future__ import annotations

import cv2
import numpy as np

from pyxis.core.plan import GeometryOp, PhotometricOp, RestorationPlan


class Cv2PageRenderer:
    def __init__(self, preview_size: int = 64):
        self.preview_size = int(preview_size)

    def render(self, original: np.ndarray, plan: RestorationPlan) -> np.ndarray:
        page = np.ascontiguousarray(np.asarray(original)[:, :, :3], dtype=np.uint8)
        matrix = None
        for op in plan.ops:
            if isinstance(op, GeometryOp):
                m = op.as_matrix()
                matrix = m if matrix is None else m @ matrix
            elif isinstance(op, PhotometricOp):
                raise NotImplementedError(f"photometric op {op.kind!r} not implemented yet")
        if matrix is not None:
            height, width = page.shape[:2]
            page = cv2.warpPerspective(
                page,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        return page

    def preview(self, page: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            np.asarray(page)[:, :, :3],
            (self.preview_size, self.preview_size),
            interpolation=cv2.INTER_AREA,
        )
        return (resized.astype(np.float32) / 255.0).astype(np.float32)
