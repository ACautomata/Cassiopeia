"""Per-page rectification pipeline orchestration."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import pymupdf

from cassiopeia.classify import ClassifierFeatureBuilder, DeformationClassifier
from cassiopeia.cues import (
    CueBackendRegistry,
    CueFeatureView,
    CueResult,
    RectificationQuality,
)
from cassiopeia.geom import (
    FlatRectifier,
    PageBoundaryDetector,
    PageRectangularityMeasurer,
)
from cassiopeia.geom.crease import (
    CreaseBlockRectifier,
    CreaseEvidenceDetector,
    CreaseModelBuilder,
    CreaseSettings,
)
from cassiopeia.geom.models import (
    GeneralUnrollResult,
    SurfaceModelEvaluator,
    SurfaceModelRenderer,
    SurfaceModelSelector,
    SurfaceModelSettings,
)
from cassiopeia.geom.unroll import (
    BoundaryCurveExtractor,
    TruthDeviationEvaluator,
)
from cassiopeia.logging_jsonl import JsonlLogWriter
from cassiopeia.synth import TruthSidecar
from cassiopeia.pdf_io import PageRasterExtractor, PdfPageWriter
from cassiopeia.photo import PhotometricProcessor

SURFACE_METHODS = {
    "cylinder": "cylinder_unroll",
    "cone": "cone_unroll",
    "general_developable": "general_developable_unroll",
}


class PageRecord:
    """Per-page JSONL log record schema and record-level annotations."""

    @staticmethod
    def create(page_index: int) -> dict:
        return {
            "page_index": page_index,
            "flags": [],
            "color_type": None,
            "photometric_flags": [],
            "error": None,
            "image_width_px": None,
            "image_height_px": None,
            "effective_dpi": None,
            "output_page_size_pt": None,
            "deformation_class": None,
            "confidence": None,
            "boundary_quad_residual": None,
            "boundary_rectangularity": None,
            # T8 crease geometry: crease line + per-block classification (or None).
            "crease_line": None,
            # T5 geometry / surface-model fields (keys present on every page).
            "surface_model": None,
            "isometric_deviation": None,
            "model_residuals": {},
            # T4 shape-cue / quality fields (all pages carry the keys; raster pages fill them).
            "shape_cues_used": [],
            "cue_sufficiency": None,
            "cues": None,
            "text_line_residual_before": None,
            "text_line_residual_after": None,
            "vertical_stroke_straightness": None,
            "quality_score": None,
            "quality_score_before": None,
            "quality_score_after": None,
            "features": {},
            "stages": {},
        }

    @staticmethod
    def mark_photometric_skipped(record: dict, reason: str) -> None:
        """Record that a page was not photometrically processed (passthrough/disabled)."""
        record["color_type"] = None
        record["photometric_flags"] = ["photometric_skipped"]
        record["stages"]["photometric"] = {"skipped": True, "reason": reason}


class TruthPageIndex:
    """Lookup of synthetic truth pages by page index."""

    def __init__(self, pages: dict) -> None:
        self.pages = pages

    @classmethod
    def load(cls, truth) -> "TruthPageIndex":
        """Normalise a truth sidecar (path or dict) into a page index."""
        if truth is None:
            return cls({})
        if isinstance(truth, (str, Path)):
            truth = TruthSidecar.read(truth)
        if not isinstance(truth, dict):
            return cls({})
        out = {}
        for page in truth.get("pages", []) or []:
            if isinstance(page, dict) and "page_index" in page:
                out[int(page["page_index"])] = page
        return cls(out)

    def get(self, page_index):
        return self.pages.get(int(page_index))

    def __bool__(self) -> bool:
        return bool(self.pages)


class CueExtractor:
    """Run a cue backend on an RGB page image (BGR is the internal convention)."""

    def __init__(self, config) -> None:
        self.config = config

    def extract(self, backend, rgb: np.ndarray):
        bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, :3][:, :, ::-1])
        try:
            return backend.extract(bgr, self.config), None
        except Exception as exc:  # best-effort: never break page output on cue failure
            return CueResult(backend=getattr(backend, "name", "unknown")), str(exc)


class CueScoringStage:
    """Compute before/after shape cues and quality scores for a raster page."""

    def __init__(self, config) -> None:
        self.config = config
        self.extractor = CueExtractor(config)

    def apply(
        self, record, input_rgb, output_rgb, before_result=None, features=None
    ) -> None:
        backend = CueBackendRegistry.get(cfg=self.config)
        if before_result is not None:
            before, err_before = before_result
        else:
            before, err_before = self.extractor.extract(backend, input_rgb)
        after, err_after = self.extractor.extract(backend, output_rgb)

        quality_before = RectificationQuality.score(before, self.config)
        quality_after = RectificationQuality.score(after, self.config)

        record["shape_cues_used"] = before.shape_cues_used()
        record["cue_sufficiency"] = bool(before.cue_sufficiency)
        cues_summary = before.summary()
        cues_summary["after"] = after.summary()
        record["cues"] = cues_summary
        record["text_line_residual_before"] = before.text_line_residual
        record["text_line_residual_after"] = after.text_line_residual
        record["vertical_stroke_straightness"] = float(
            before.vertical_stroke_straightness
        )
        record["features"] = (
            dict(features)
            if features is not None
            else CueFeatureView.from_cues(before, self.config)
        )
        record["quality_score_before"] = quality_before
        record["quality_score_after"] = quality_after
        record["quality_score"] = quality_after

        before_stage = before.summary()
        before_stage["quality_score"] = quality_before
        after_stage = after.summary()
        after_stage["quality_score"] = quality_after
        if err_before:
            before_stage["error"] = err_before
        if err_after:
            after_stage["error"] = err_after
        stages = record.get("stages")
        if not isinstance(stages, dict):
            stages = {}
        stages["cues_before"] = before_stage
        stages["cues_after"] = after_stage
        record["stages"] = stages


class FlatGeometryStage:
    """T3 geometry stage: planar (homography) rectification with single resample.

    Returns ``(output_rgb, record_fields)``.  When no page boundary is found the
    original pixels pass through unchanged and ``boundary_not_found`` is flagged.
    """

    def __init__(self, config) -> None:
        self.config = config

    def apply(self, rgb):
        boundary = PageBoundaryDetector(self.config).detect(rgb)
        if not boundary.found:
            fields = {
                "flags": ["boundary_not_found"],
                "deformation_class": None,
                "boundary_quad_residual": None,
                "boundary_rectangularity": None,
                "passthrough": True,
                "stages": {
                    "geometry": {
                        "boundary_found": False,
                        "reason": boundary.reason,
                    }
                },
            }
            if boundary.residual is not None:
                fields["stages"]["geometry"]["candidate_quad_residual"] = float(
                    boundary.residual
                )
            return rgb, fields
        result = FlatRectifier(self.config).rectify(rgb, boundary)
        residual = float(boundary.residual)
        rectangularity = float(result.rectangularity)
        fields = {
            "flags": [],
            "deformation_class": "flat",
            "boundary_quad_residual": residual,
            "boundary_rectangularity": rectangularity,
            "stages": {
                "geometry": {
                    "boundary_found": True,
                    "method": "homography",
                    "quad": [[float(x), float(y)] for x, y in boundary.quad],
                    "background_rgb": [float(v) for v in boundary.background_rgb],
                    "boundary_quad_residual": residual,
                    "boundary_rectangularity": rectangularity,
                    "refined": bool(boundary.refined),
                }
            },
        }
        return result.image, fields


class TruthDeviationResolver:
    """Resolve truth-based and isometric deviation for a rectified page."""

    @staticmethod
    def resolve(result, truth_page, fallback_residual):
        """Return (truth_deviation_or_None, isometric_deviation)."""
        truth_dev = (
            TruthDeviationEvaluator.evaluate(result, truth_page) if truth_page else None
        )
        if truth_dev is not None:
            return truth_dev, float(truth_dev["normalized"])
        return None, float(fallback_residual)


class CurvedGeometryStage:
    """T5/T6 curved-page geometry: select a surface model simple-to-complex.

    Candidate models are evaluated in the order cylinder -> cone ->
    general_developable (``--force-model`` bypasses tolerance selection).
    Returns ``(output_rgb, record_fields)`` or ``None`` when the selected
    model is unavailable (caller then falls back to the planar path).
    """

    def __init__(self, config) -> None:
        self.config = config

    def apply(
        self, rgb, cues_before, curves, signals, truth_page, force_model=None
    ):
        config = self.config
        base = {
            "flags": [],
            "deformation_class": "smoothly_curved",
            "surface_model": None,
            "isometric_deviation": None,
            "model_residuals": {},
            "boundary_quad_residual": None,
            "boundary_rectangularity": None,
        }
        evaluation = SurfaceModelEvaluator(config).evaluate(
            rgb,
            cues=cues_before,
            curves=curves,
        )
        selection = SurfaceModelSelector(config).choose(
            evaluation, force_model=force_model
        )
        residuals = dict(selection.residuals)
        base["model_residuals"] = residuals
        base["surface_model"] = selection.model_name
        tolerance = None
        if selection.model_name is not None:
            tolerance = float(
                SurfaceModelSettings.tolerance(config, selection.model_name)
            )
        selection_info = {
            "model": selection.model_name,
            "forced_model": bool(selection.forced),
            "reason": selection.reason,
            "tolerance": tolerance,
            "model_residuals": residuals,
            "model_fit": evaluation.fit_summary(),
        }

        # Cue-insufficient pages keep the T5 pass-through behaviour: the model
        # residuals are still evaluated/logged, but the page is not unrolled.
        if cues_before is not None and not bool(cues_before.cue_sufficiency):
            base["flags"] = ["unfold_skipped"]
            geom = {
                "method": (
                    f"{selection.model_name}_unroll_skipped"
                    if selection.model_name
                    else "surface_model_unroll_skipped"
                ),
                "reason": "cue_sufficiency false",
                "dispatch": signals,
                "boundary": curves.summary() if curves is not None else None,
                "model_residuals": residuals,
                "selection": selection_info,
            }
            base["stages"] = {"geometry": geom}
            return rgb, base

        result = SurfaceModelRenderer(config).render(
            rgb, curves, evaluation, selection.model_name
        )
        if result is None:
            return None

        method = SURFACE_METHODS.get(selection.model_name, "surface_model_unroll")
        geom = {
            "method": method,
            "dispatch": signals,
            "surface_model": selection.model_name,
            "forced_model": bool(selection.forced),
            "selection_reason": selection.reason,
            "model_residuals": residuals,
            "selection": selection_info,
        }

        geom.update(result.model.diagnostics())
        if curves is not None:
            geom["boundary"] = curves.summary()
        truth_dev, isometric_dev = TruthDeviationResolver.resolve(
            result, truth_page, float(residuals[selection.model_name])
        )
        if truth_dev is not None:
            geom["truth_deviation"] = truth_dev
        geom["isometric_deviation"] = isometric_dev

        base["isometric_deviation"] = isometric_dev
        base["stages"] = {"geometry": geom}
        return result.image, base

    def rectify_curved(
        self, rgb, cues_before, curves, classification, truth_page, force_model=None
    ):
        """Curved-surface dispatch hook: T7 class -> T6 surface-model selection.

        The classifier has already decided the page is curved (smoothly_curved or
        creased); T6 evaluates cylinder -> cone -> general_developable (or honours
        ``--force-model``) and renders the selected model.
        """
        return self.apply(
            rgb,
            cues_before,
            curves,
            classification.as_log(),
            truth_page,
            force_model=force_model,
        )


class FlatBlockMapping:
    """Block-local flat frame <-> input image mapping for a flat block quad."""

    def __init__(self, homography, width_out, height_out):
        self.homography = np.asarray(homography, dtype=float)
        self.inverse = np.linalg.inv(self.homography)
        self.width_out = int(width_out)
        self.height_out = int(height_out)

    @staticmethod
    def apply_projective(matrix, x, y):
        """Apply a 3x3 homography in continuous pixel coordinates."""
        x_arr = np.asarray(x, dtype=float) - 0.5
        y_arr = np.asarray(y, dtype=float) - 0.5
        denom = matrix[2, 0] * x_arr + matrix[2, 1] * y_arr + matrix[2, 2]
        u = (matrix[0, 0] * x_arr + matrix[0, 1] * y_arr + matrix[0, 2]) / denom
        v = (matrix[1, 0] * x_arr + matrix[1, 1] * y_arr + matrix[1, 2]) / denom
        return u + 0.5, v + 0.5

    def flat_to_image(self, u, v):
        return self.apply_projective(self.inverse, u, v)

    def image_to_flat(self, x, y):
        return self.apply_projective(self.homography, x, y)


class FullModelBlockMapping:
    """Block-local flat frame mapping backed by the full-page crease model."""

    def __init__(self, model, col_start, width_out, height_out):
        self.model = model
        self.col_start = float(col_start)
        self.width_out = int(width_out)
        self.height_out = int(height_out)

    def flat_to_image(self, u, v):
        return self.model.flat_to_image(np.asarray(u, dtype=float) + self.col_start, v)

    def image_to_flat(self, x, y):
        u, v = self.model.image_to_flat(x, y)
        return np.asarray(u, dtype=float) - self.col_start, v


class StitchedBlockMapping:
    """Composite mapping: left block + right block stitched side by side."""

    def __init__(self, left, right, split_u, split_image_x, width_out, height_out):
        self.left = left
        self.right = right
        self.split_u = float(split_u)
        self.split_image_x = float(split_image_x)
        self.width_out = int(width_out)
        self.height_out = int(height_out)

    def flat_to_image(self, u, v):
        u_arr = np.asarray(u, dtype=float)
        v_arr = np.asarray(v, dtype=float)
        xl, yl = self.left.flat_to_image(u_arr, v_arr)
        xr, yr = self.right.flat_to_image(u_arr - self.split_u, v_arr)
        m = u_arr < self.split_u
        return np.where(m, xl, xr), np.where(m, yl, yr)

    def image_to_flat(self, x, y):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        ul, vl = self.left.image_to_flat(x_arr, y_arr)
        ur, vr = self.right.image_to_flat(x_arr, y_arr)
        m = x_arr <= self.split_image_x
        return np.where(m, ul, self.split_u + np.asarray(ur, dtype=float)), np.where(
            m, vl, vr
        )


class CreaseBlockRectification:
    """Rectify one crease block with its own class-selected branch."""

    def __init__(self, config, crease_x, rgb, full_model, model_residual):
        self.config = config
        self.crease_x = crease_x
        self.rgb = rgb
        self.full_model = full_model
        self.model_residual = model_residual

    def rectify(
        self,
        block_rgb,
        block_cues,
        block_curves,
        block_features,
        block_cls,
        width_block,
        height_out,
        col_start,
        col_end,
        x_range,
    ):
        config = self.config
        cls_name = block_cls.deformation_class
        boundary_found = bool(block_features.get("boundary_found"))
        if cls_name == "flat":
            boundary = PageBoundaryDetector(config).detect(block_rgb)
            if boundary.found:
                flat_result = FlatRectifier(config).rectify(
                    block_rgb,
                    boundary,
                    out_size=(int(width_block), int(height_out)),
                )
                return {
                    "image": flat_result.image,
                    "mapping": FlatBlockMapping(
                        flat_result.homography, width_block, height_out
                    ),
                    "surface_model": None,
                    "rectification": "homography",
                    "selection_reason": "flat_block_homography",
                    "model_residuals": {},
                    "remap_calls": 1,
                    "boundary_quad_residual": (
                        float(boundary.residual)
                        if boundary.residual is not None
                        else None
                    ),
                    "boundary_rectangularity": float(flat_result.rectangularity),
                }
        elif cls_name in ("smoothly_curved", "creased") or (
            cls_name == "unclassified" and boundary_found
        ):
            evaluation = SurfaceModelEvaluator(config).evaluate(
                block_rgb,
                cues=block_cues,
                curves=block_curves,
                width_out=int(width_block),
                height_out=int(height_out),
                center_x=self.crease_x,
            )
            selection = SurfaceModelSelector(config).choose(evaluation)
            rendered = None
            if selection.model_name is not None:
                rendered = SurfaceModelRenderer(config).render(
                    block_rgb,
                    evaluation.curves,
                    evaluation,
                    selection.model_name,
                )
            if rendered is not None:
                return {
                    "image": rendered.image,
                    "mapping": rendered.mapping,
                    "surface_model": selection.model_name,
                    "rectification": SURFACE_METHODS.get(
                        selection.model_name, "surface_model_unroll"
                    ),
                    "selection_reason": selection.reason,
                    "model_residuals": {
                        k: float(v) for k, v in selection.residuals.items()
                    },
                    "remap_calls": int(getattr(rendered, "remap_calls", 1)),
                    "boundary_quad_residual": None,
                    "boundary_rectangularity": None,
                }
        # Fallback: render the block columns from the full-page general crease model.
        image = CreaseBlockRectifier(config).render_block(
            self.rgb, self.full_model, col_start, col_end, x_range
        )
        return {
            "image": image,
            "mapping": FullModelBlockMapping(
                self.full_model, col_start, width_block, height_out
            ),
            "surface_model": "general_developable",
            "rectification": "crease_model_fallback",
            "selection_reason": f"{cls_name}_block_fallback",
            "model_residuals": {"general_developable": float(self.model_residual)},
            "remap_calls": 1,
            "boundary_quad_residual": None,
            "boundary_rectangularity": None,
        }


class CreaseGeometryStage:
    """T8 creased-page geometry: dual-evidence crease split, per-block
    classification and rectification, and stitching.

    Returns ``(output_rgb, record_fields)`` or ``None`` when the crease
    geometry cannot be built (caller falls back to the smoothly-curved path).
    """

    def __init__(self, config) -> None:
        self.config = config
        self.cue_extractor = CueExtractor(config)

    def apply(
        self,
        rgb,
        cues_before,
        curves,
        classification,
        crease_evidence,
        truth_page,
        backend=None,
    ):
        config = self.config
        if curves is None or not isinstance(crease_evidence, dict):
            return None
        ridge = crease_evidence.get("ridge_line")
        if not isinstance(ridge, dict):
            return None
        crease_x = float(ridge.get("x_at_mid", ridge["point"][0]))
        if not np.isfinite(crease_x):
            return None
        height_img, width_img = rgb.shape[:2]
        x0_page, y0_page, x1_page, y1_page = self._page_extent(curves, rgb)
        ccfg = CreaseSettings.from_config(config)
        if crease_x <= x0_page or crease_x >= x1_page:
            return None
        area_total = max((x1_page - x0_page) * (y1_page - y0_page), 1e-9)
        left_frac = (crease_x - x0_page) * (y1_page - y0_page) / area_total
        right_frac = (x1_page - crease_x) * (y1_page - y0_page) / area_total
        min_area = float(ccfg["block_min_area_fraction"])
        if left_frac < min_area or right_frac < min_area:
            return None

        # Recover the vertical-ruling cross-section and split the flat arc length
        # at the crease column to size the two output blocks.
        model, model_residual = CreaseModelBuilder(config).build(
            curves,
            int(width_img),
            int(height_img),
            int(width_img),
            cues=cues_before,
            center_x=crease_x,
        )
        if model is None:
            return None
        u_split = CreaseBlockRectifier(config).split_u(model, crease_x)
        if u_split is None:
            return None
        width_out = int(model.width_out)
        height_out = int(model.height_out)
        u_split_val = float(np.clip(u_split, 0.0, float(width_out)))
        w_left = int(round(u_split_val))
        w_right = width_out - w_left
        min_width = float(ccfg["splitting_min_width_fraction"]) * width_out
        if w_left < min_width or w_right < min_width:
            return None

        # Split along the crease line into two block rasters and re-run cues +
        # classification on each block independently.
        if backend is None:
            backend = CueBackendRegistry.get(cfg=config)
        left_rgb, right_rgb, xi = self._split_block_images(rgb, crease_x)
        block_cfg = self._block_classifier_config(config)
        block_defs = [
            {
                "side": "left",
                "rgb": left_rgb,
                "bbox": [x0_page, y0_page, crease_x, y1_page],
                "width": w_left,
                "col_start": 0,
                "col_end": w_left,
                "x_range": (float(model.x_left), float(crease_x)),
            },
            {
                "side": "right",
                "rgb": right_rgb,
                "bbox": [crease_x, y0_page, x1_page, y1_page],
                "width": w_right,
                "col_start": w_left,
                "col_end": width_out,
                "x_range": (float(crease_x), float(model.x_right)),
            },
        ]
        blocks_log = []
        block_images = []
        block_mappings = []
        remap_total = 0
        left_curves = None
        block_rectification = CreaseBlockRectification(
            config, crease_x, rgb, model, model_residual
        )
        for spec in block_defs:
            block_rgb = spec["rgb"]
            block_cues, _ = self.cue_extractor.extract(backend, block_rgb)
            block_curves = BoundaryCurveExtractor(config).extract(block_rgb)
            if spec["side"] == "left":
                left_curves = block_curves
            block_features = ClassifierFeatureBuilder.build(
                block_cues, block_curves, block_cfg, crease_evidence=None
            )
            block_cls = DeformationClassifier.classify(block_features, block_cfg)
            rectified = block_rectification.rectify(
                block_rgb,
                block_cues,
                block_curves,
                block_features,
                block_cls,
                spec["width"],
                height_out,
                spec["col_start"],
                spec["col_end"],
                spec["x_range"],
            )
            block_images.append(rectified["image"])
            block_mappings.append(rectified["mapping"])
            remap_total += int(rectified["remap_calls"])
            blocks_log.append(
                {
                    "side": spec["side"],
                    "bbox": [float(v) for v in spec["bbox"]],
                    "deformation_class": block_cls.deformation_class,
                    "surface_model": rectified["surface_model"],
                    "confidence": float(block_cls.confidence),
                    "curvature": float(
                        block_features.get("text_line_curvature_mean", 0.0)
                    ),
                    "boundary_height_sag": block_features.get("boundary_height_sag"),
                    "rectification": rectified["rectification"],
                    "selection_reason": rectified["selection_reason"],
                    "model_residuals": rectified["model_residuals"],
                    "output_columns": [int(spec["col_start"]), int(spec["col_end"])],
                    "classify": block_cls.as_log(),
                }
            )

        output_rgb = np.empty((height_out, width_out, 3), dtype=np.uint8)
        output_rgb[:, :w_left] = block_images[0]
        output_rgb[:, w_left:] = block_images[1]

        if left_curves is not None:
            split_image_x = float(left_curves.x_right) - 0.5
        else:
            split_image_x = float(crease_x)
        mapping = StitchedBlockMapping(
            block_mappings[0],
            block_mappings[1],
            float(w_left),
            split_image_x,
            width_out,
            height_out,
        )
        split_info = {
            "u_split": float(u_split_val),
            "w_left": int(w_left),
            "w_right": int(w_right),
            "left_x_range": [float(model.x_left), float(crease_x)],
            "right_x_range": [float(crease_x), float(model.x_right)],
            "remap_calls": int(remap_total),
            "block_rectification": {
                "left": blocks_log[0]["rectification"],
                "right": blocks_log[1]["rectification"],
            },
        }

        ridge_y_mid = float(ridge.get("y_mid", 0.5 * (y0_page + y1_page)))
        slope = float(ridge.get("slope_dx_dy", 0.0))
        x_at_top = crease_x + slope * (y0_page - ridge_y_mid)
        x_at_bottom = crease_x + slope * (y1_page - ridge_y_mid)
        crease_line = {
            "coordinate_frame": (
                "input image continuous pixels (pixel (c,r) centre at (c+0.5,r+0.5))"
            ),
            "point": [float(crease_x), float(ridge_y_mid)],
            "direction": [float(v) for v in ridge.get("direction", [0.0, 1.0])],
            "x_at_mid": float(crease_x),
            "x_top": float(x_at_top),
            "x_bottom": float(x_at_bottom),
            "y_mid": float(ridge_y_mid),
            "slope_dx_dy": float(slope),
            "polarity": ridge.get("polarity"),
            "strength": float(ridge.get("strength", 0.0)),
            "contrast": float(ridge.get("contrast", 0.0)),
            "support": float(ridge.get("support", 0.0)),
            "blocks": blocks_log,
        }

        result = GeneralUnrollResult(
            image=output_rgb,
            mapping=mapping,
            model=model,
            curves=curves,
            remap_calls=int(remap_total),
        )
        truth_dev, isometric_dev = TruthDeviationResolver.resolve(
            result, truth_page, float(model_residual)
        )
        residuals = {"general_developable": float(model_residual)}
        boundary_rect = None
        if curves.background_rgb is not None:
            try:
                boundary_rect = float(
                    PageRectangularityMeasurer(config).measure(
                        output_rgb, curves.background_rgb
                    )
                )
            except Exception:
                boundary_rect = None
        boundary_quad_res = self._rectified_boundary_quad_residual(
            curves, mapping, width_out, height_out
        )
        geom = {
            "method": "crease_split_unroll",
            "dispatch": classification.as_log(),
            "surface_model": None,
            "crease_detection": crease_evidence,
            "crease_line": crease_line,
            "split": split_info,
            "blocks": blocks_log,
            "model_residuals": residuals,
            "isometric_deviation": isometric_dev,
            "remap_calls": int(remap_total),
            "boundary": curves.summary(),
            "boundary_quad_residual": boundary_quad_res,
            "boundary_rectangularity": boundary_rect,
        }
        geom.update(model.diagnostics())
        if truth_dev is not None:
            geom["truth_deviation"] = truth_dev
        fields = {
            "flags": [],
            "deformation_class": "creased",
            "surface_model": None,
            "isometric_deviation": isometric_dev,
            "model_residuals": residuals,
            "boundary_quad_residual": boundary_quad_res,
            "boundary_rectangularity": boundary_rect,
            "crease_line": crease_line,
            "stages": {"geometry": geom},
        }
        return output_rgb, fields

    @staticmethod
    def _page_extent(curves, rgb):
        height, width = rgb.shape[:2]
        if curves is not None:
            x0 = float(curves.x_left)
            x1 = float(curves.x_right)
            y0 = float(min(curves.y_top.min(), curves.y_bottom.min()))
            y1 = float(max(curves.y_top.max(), curves.y_bottom.max()))
            return x0, y0, x1, y1
        return 0.0, 0.0, float(width), float(height)

    @staticmethod
    def _split_block_images(rgb, crease_x):
        """Split the input raster along the crease column into left/right blocks.

        The complement side of each block is filled with the canvas background
        colour (median of the image border) so the block re-enters the cue backend
        as a stand-alone page raster.
        """
        arr = np.asarray(rgb)
        height, width = arr.shape[:2]
        border = np.concatenate(
            [arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0
        ).reshape(-1, arr.shape[2])
        bg = np.median(border, axis=0).astype(arr.dtype)
        xi = int(round(float(crease_x) - 0.5))
        xi = int(np.clip(xi, 1, width - 1))
        left = arr.copy()
        left[:, xi:] = bg[None, None, :]
        right = arr.copy()
        right[:, :xi] = bg[None, None, :]
        return left, right, xi

    @staticmethod
    def _block_classifier_config(config):
        """Classifier config for a half-page block (block-level cues are weaker).

        A single crease side is only half as wide, so its baseline curvature and
        boundary height sag are smaller than on the full page; lower those two
        flat tolerances to the configured ``block_curvature_min`` scale.  The
        caller's config is not mutated.
        """
        ccfg = CreaseSettings.from_config(config)
        block_cfg = copy.deepcopy(config) if isinstance(config, dict) else {}
        clf = dict(block_cfg.get("classifier") or {})
        curv_min = float(ccfg["block_curvature_min"])
        existing_curv = float(clf.get("curvature_zero_tol", 0.02))
        clf["curvature_zero_tol"] = min(existing_curv, curv_min)
        existing_sag = float(clf.get("boundary_sag_zero_tol", 0.005))
        clf["boundary_sag_zero_tol"] = min(existing_sag, curv_min / 3.0)
        block_cfg["classifier"] = clf
        return block_cfg

    @staticmethod
    def _rectified_boundary_quad_residual(curves, mapping, width_out, height_out):
        """RMS distance of the unrolled top/bottom boundary curves from the frame."""
        if curves is None or mapping is None:
            return None
        try:
            xs = np.asarray(curves.xs, dtype=float)
            top_u, top_v = mapping.image_to_flat(
                xs, np.asarray(curves.y_top, dtype=float)
            )
            bot_u, bot_v = mapping.image_to_flat(
                xs, np.asarray(curves.y_bottom, dtype=float)
            )
            u = np.concatenate(
                [np.asarray(top_u, dtype=float), np.asarray(bot_u, dtype=float)]
            )
            v = np.concatenate(
                [np.asarray(top_v, dtype=float), np.asarray(bot_v, dtype=float)]
            )
            dist = np.minimum(
                np.minimum(np.abs(u), np.abs(u - float(width_out))),
                np.minimum(np.abs(v), np.abs(v - float(height_out))),
            )
            diagonal = math.hypot(float(width_out), float(height_out))
            value = float(np.sqrt(np.mean(dist**2)) / max(diagonal, 1e-9))
            return value if math.isfinite(value) else None
        except Exception:
            return None


class GeometryDispatcher:
    """Classifier-driven geometry dispatch (T7) over T6 surface models.

    * flat -> T3 planar homography
    * smoothly_curved -> curved branch (T6 surface-model selection)
    * creased -> T8 crease split, per-block classification/rectification, stitch
    * unclassified -> boundary homography fallback if a boundary is found,
      else pass-through; both carry ``low_confidence``.
    """

    def __init__(self, config) -> None:
        self.flat = FlatGeometryStage(config)
        self.curved = CurvedGeometryStage(config)
        self.creased = CreaseGeometryStage(config)

    def apply(
        self,
        input_rgb,
        cues_before,
        classification,
        curves,
        truth_page=None,
        force_model=None,
        crease_evidence=None,
        backend=None,
    ):
        rgb = np.asarray(input_rgb)
        cls = classification.deformation_class
        dispatch = classification.as_log()

        if cls == "creased":
            creased = self.creased.apply(
                rgb,
                cues_before,
                curves,
                classification,
                crease_evidence,
                truth_page,
                backend=backend,
            )
            if creased is not None:
                output_rgb, fields = creased
                geom = dict(fields.get("stages", {}).get("geometry", {}))
                geom["dispatch"] = dispatch
                fields["stages"] = {"geometry": geom}
                return output_rgb, fields
            # Crease geometry unavailable: fall back to the smooth curved branch
            # and flag the fallback (the page stays classified as creased).
            curved = self.curved.rectify_curved(
                rgb,
                cues_before,
                curves,
                classification,
                truth_page,
                force_model=force_model,
            )
            if curved is not None:
                output_rgb, fields = curved
                fields = dict(fields)
                fields["deformation_class"] = "creased"
                flags = list(fields.get("flags", []))
                if "crease_fallback" not in flags:
                    flags.append("crease_fallback")
                fields["flags"] = flags
                geom = dict(fields.get("stages", {}).get("geometry", {}))
                geom["dispatch"] = dispatch
                fields["stages"] = {"geometry": geom}
                return output_rgb, fields
            output_rgb, fields = self.flat.apply(rgb)
            fields = dict(fields)
            fields["deformation_class"] = "creased"
            flags = list(fields.get("flags", []))
            if "crease_fallback" not in flags:
                flags.append("crease_fallback")
            fields["flags"] = flags
            geom = dict(fields.get("stages", {}).get("geometry", {}))
            geom["dispatch"] = dispatch
            fields["stages"] = {"geometry": geom}
            return output_rgb, fields

        if cls == "smoothly_curved":
            curved = self.curved.rectify_curved(
                rgb,
                cues_before,
                curves,
                classification,
                truth_page,
                force_model=force_model,
            )
            if curved is not None:
                output_rgb, fields = curved
                fields = dict(fields)
                geom = dict(fields.get("stages", {}).get("geometry", {}))
                geom["dispatch"] = dispatch
                fields["stages"] = {"geometry": geom}
                return output_rgb, fields
            # Model fit failed: fall back to the planar/passthrough path.
            output_rgb, fields = self.flat.apply(rgb)
            fields = dict(fields)
            fields["deformation_class"] = cls
            geom = dict(fields.get("stages", {}).get("geometry", {}))
            geom["dispatch"] = dispatch
            fields["stages"] = {"geometry": geom}
            return output_rgb, fields

        if cls == "unclassified":
            output_rgb, fields = self.flat.apply(rgb)
            fields = dict(fields)
            geom = dict(fields.get("stages", {}).get("geometry", {}))
            boundary_found = bool(geom.get("boundary_found", False))
            flags = ["low_confidence"]
            if not boundary_found:
                flags = ["boundary_not_found", "low_confidence"]
            insuff = cues_before is None or not bool(cues_before.cue_sufficiency)
            if insuff:
                flags.append("unfold_skipped")
            geom["dispatch"] = dispatch
            geom["fallback"] = "homography" if boundary_found else "passthrough"
            fields["flags"] = flags
            fields["deformation_class"] = "unclassified"
            fields["stages"] = {"geometry": geom}
            return output_rgb, fields

        # Default: flat -> T3 planar homography.
        output_rgb, fields = self.flat.apply(rgb)
        fields = dict(fields)
        fields["deformation_class"] = "flat"
        geom = dict(fields.get("stages", {}).get("geometry", {}))
        geom["dispatch"] = dispatch
        fields["stages"] = {"geometry": geom}
        return output_rgb, fields


class PageRectifier:
    """Rectify one PDF page and build its JSONL log record."""

    def __init__(
        self,
        config,
        page_size=None,
        jpeg_quality=None,
        demoire=False,
        truth_pages=None,
        force_model=None,
    ) -> None:
        self.config = config
        self.page_size = page_size
        self.jpeg_quality = jpeg_quality
        self.demoire = demoire
        self.truth_pages = truth_pages
        self.force_model = force_model
        self.cue_extractor = CueExtractor(config)
        self.geometry = GeometryDispatcher(config)
        self.cue_scoring = CueScoringStage(config)

    def output_page_size(self, page):
        if self.page_size is not None:
            return self.page_size
        rect = page.mediabox
        return (rect.width, rect.height)

    def process(self, in_doc, out_doc, page_index) -> dict:
        config = self.config
        record = PageRecord.create(page_index)
        page = in_doc[page_index]
        try:
            raster = PageRasterExtractor.extract(in_doc, page, config["pdf"])
            has_text = bool(page.get_text().strip()) if raster is not None else False
        except Exception as exc:
            PdfPageWriter.passthrough_page(out_doc, in_doc, page_index, self.page_size)
            record["flags"].append("corrupted")
            record["error"] = f"raster extraction failed: {exc}"
            PageRecord.mark_photometric_skipped(record, "corrupted")
            return record
        if raster is None:
            PdfPageWriter.passthrough_page(out_doc, in_doc, page_index, self.page_size)
            record["flags"].append("vector")
            PageRecord.mark_photometric_skipped(record, "vector")
            return record

        if has_text:
            record["flags"].append("text_layer_dropped")

        input_width_pt = page.rect.width
        effective_dpi = (
            raster.width / (input_width_pt / 72.0) if input_width_pt > 0 else 0.0
        )
        record["image_width_px"] = raster.width
        record["image_height_px"] = raster.height
        record["effective_dpi"] = effective_dpi
        # PDF page boxes are stored as float32, so allow a tiny tolerance at the threshold.
        if effective_dpi < float(config["pdf"]["min_dpi"]) - 1e-3:
            record["flags"].append("low_resolution")

        # Probe cues on the input once; reused for the T7 classifier features and
        # for the before-cues stage (after cues are computed on the output).
        backend = CueBackendRegistry.get(cfg=config)
        before_result = self.cue_extractor.extract(backend, raster.rgb)
        truth_page = None
        if self.truth_pages:
            truth_page = self.truth_pages.get(int(page_index))

        # T7 rule-based classifier: pure function of the extracted input cues and
        # boundary height-sag signal; drives the geometry dispatch below.
        curves = BoundaryCurveExtractor(config).extract(raster.rgb)
        # T8 dual-evidence crease detection (ridge line + curvature sign change),
        # computed once per page and recorded in the classifier features/stages.
        crease_evidence = CreaseEvidenceDetector(config).detect(
            raster.rgb, before_result[0]
        )
        features = ClassifierFeatureBuilder.build(
            before_result[0], curves, config, crease_evidence=crease_evidence
        )
        classification = DeformationClassifier.classify(features, config)
        record["confidence"] = classification.confidence
        record["stages"]["classify"] = classification.as_log()
        record["stages"]["crease_detection"] = crease_evidence

        # Classifier-driven geometry dispatch: flat -> homography, smoothly_curved
        # -> curved branch, creased -> crease split/block/stitch, unclassified ->
        # homography fallback or pass-through with low_confidence.
        output_rgb, geometry_fields = self.geometry.apply(
            raster.rgb,
            before_result[0],
            classification,
            curves,
            truth_page=truth_page,
            force_model=self.force_model,
            crease_evidence=crease_evidence,
            backend=backend,
        )
        record["flags"].extend(geometry_fields.get("flags", []))
        geometry_passthrough = bool(geometry_fields.get("passthrough")) or (
            "unfold_skipped" in record["flags"]
        )
        if geometry_passthrough:
            if "unfold_skipped" in record["flags"]:
                photometric_skip_reason = "unfold_skipped"
            elif "boundary_not_found" in record["flags"]:
                photometric_skip_reason = "boundary_not_found"
            else:
                photometric_skip_reason = "passthrough"
        else:
            photometric_skip_reason = None
        record["deformation_class"] = geometry_fields.get("deformation_class")
        record["surface_model"] = geometry_fields.get("surface_model")
        record["isometric_deviation"] = geometry_fields.get("isometric_deviation")
        record["model_residuals"] = geometry_fields.get("model_residuals", {})
        record["crease_line"] = geometry_fields.get("crease_line")
        record["boundary_quad_residual"] = geometry_fields.get(
            "boundary_quad_residual"
        )
        record["boundary_rectangularity"] = geometry_fields.get(
            "boundary_rectangularity"
        )
        record["stages"]["geometry"] = geometry_fields["stages"]["geometry"]

        width_pt, height_pt = self.output_page_size(page)
        record["output_page_size_pt"] = [width_pt, height_pt]
        self.cue_scoring.apply(
            record,
            raster.rgb,
            output_rgb,
            before_result=before_result,
            features=features,
        )

        # T9 photometric stage runs right before the PDF page is written and
        # never changes pixel dimensions or page geometry.
        photometric_cfg = config.get("photometric", {})
        if not photometric_cfg.get("enabled", True):
            PdfPageWriter.write_image_page(out_doc, output_rgb, width_pt, height_pt)
            PageRecord.mark_photometric_skipped(record, "disabled")
        elif photometric_skip_reason is not None:
            # Pass-through / unfold-skipped pages are emitted verbatim without
            # photometric processing (spec: vector and passthrough pages skipped).
            PdfPageWriter.write_image_page(out_doc, output_rgb, width_pt, height_pt)
            PageRecord.mark_photometric_skipped(record, photometric_skip_reason)
        else:
            photo_result = PhotometricProcessor.process(
                output_rgb,
                photometric_cfg,
                demoire=self.demoire,
                jpeg_quality=self.jpeg_quality,
            )
            PdfPageWriter.write_photometric_page(
                out_doc, photo_result, width_pt, height_pt
            )
            record["color_type"] = photo_result.color_type
            record["photometric_flags"] = photo_result.flags
            record["stages"]["photometric"] = photo_result.stats
        return record


class PdfRectifier:
    """Rectify every page of a PDF and write the output PDF plus JSONL log."""

    def __init__(
        self,
        config,
        page_size=None,
        jpeg_quality=None,
        demoire=False,
        truth=None,
        force_model=None,
    ) -> None:
        self.config = config
        self.page_size = page_size
        self.jpeg_quality = jpeg_quality
        self.demoire = demoire
        self.truth = truth
        self.force_model = force_model

    def rectify(self, input_path, output_path, log_path) -> list[dict]:
        truth_pages = TruthPageIndex.load(self.truth)
        in_doc = pymupdf.open(str(input_path))
        out_doc = pymupdf.open()
        records = []
        page_rectifier = PageRectifier(
            self.config,
            page_size=self.page_size,
            jpeg_quality=self.jpeg_quality,
            demoire=self.demoire,
            truth_pages=truth_pages,
            force_model=self.force_model,
        )
        try:
            for page_index in range(len(in_doc)):
                started = time.perf_counter()
                record = page_rectifier.process(in_doc, out_doc, page_index)
                record["processing_time_ms"] = (
                    time.perf_counter() - started
                ) * 1000.0
                if record.get("output_page_size_pt") is None:
                    out_rect = out_doc[len(out_doc) - 1].mediabox
                    record["output_page_size_pt"] = [out_rect.width, out_rect.height]
                records.append(record)
            out_doc.save(str(output_path))
        finally:
            out_doc.close()
            in_doc.close()
        JsonlLogWriter.write(log_path, records)
        return records
