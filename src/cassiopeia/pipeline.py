"""Per-page rectification pipeline orchestration."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pymupdf

from cassiopeia.classify import build_features, classify
from cassiopeia.cues import (
    CueResult,
    features_from_cues,
    get_backend,
    score_quality,
)
from cassiopeia.geom import detect_page_boundary, rectify_flat
from cassiopeia.geom.crease import (
    build_crease_model,
    crease_cfg,
    crease_split_u,
    detect_crease_evidence,
    rectify_crease_blocks,
)
from cassiopeia.geom.models import (
    GeneralUnrollResult,
    choose_surface_model,
    evaluate_surface_models,
    model_tolerance,
    render_surface_model,
)
from cassiopeia.geom.unroll import (
    compute_truth_deviation,
    extract_boundary_curves,
)
from cassiopeia.logging_jsonl import write_jsonl
from cassiopeia.pdf_io import (
    extract_page_raster,
    passthrough_page,
    write_image_page,
    write_photometric_page,
)
from cassiopeia.photo import process_photometric


def _output_page_size(page, page_size):
    if page_size is not None:
        return page_size
    rect = page.mediabox
    return (rect.width, rect.height)


def _new_record(page_index: int) -> dict:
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


def _apply_flat_geometry(rgb, config):
    """T3 geometry stage: planar (homography) rectification with single resample.

    Returns ``(output_rgb, record_fields)``.  When no page boundary is found the
    original pixels pass through unchanged and ``boundary_not_found`` is flagged.
    """
    boundary = detect_page_boundary(rgb, config)
    if not boundary.found:
        fields = {
            "flags": ["boundary_not_found"],
            "deformation_class": None,
            "boundary_quad_residual": None,
            "boundary_rectangularity": None,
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
    result = rectify_flat(rgb, boundary, config)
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


_SURFACE_METHODS = {
    "cylinder": "cylinder_unroll",
    "cone": "cone_unroll",
    "general_developable": "general_developable_unroll",
}


def _apply_curved_geometry(
    rgb, config, cues_before, curves, signals, truth_page, force_model=None
):
    """T5/T6 curved-page geometry: select a surface model simple-to-complex.

    Candidate models are evaluated in the order cylinder -> cone ->
    general_developable (``--force-model`` bypasses tolerance selection).
    Returns ``(output_rgb, record_fields)`` or ``None`` when the selected
    model is unavailable (caller then falls back to the planar path).
    """
    base = {
        "flags": [],
        "deformation_class": "smoothly_curved",
        "surface_model": None,
        "isometric_deviation": None,
        "model_residuals": {},
        "boundary_quad_residual": None,
        "boundary_rectangularity": None,
    }
    evaluation = evaluate_surface_models(
        rgb,
        config=config,
        cues=cues_before,
        curves=curves,
    )
    selection = choose_surface_model(evaluation, config, force_model=force_model)
    residuals = dict(selection.residuals)
    base["model_residuals"] = residuals
    base["surface_model"] = selection.model_name
    tolerance = None
    if selection.model_name is not None:
        tolerance = float(model_tolerance(config, selection.model_name))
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

    result = render_surface_model(
        rgb, config, curves, evaluation, selection.model_name
    )
    if result is None:
        return None

    method = _SURFACE_METHODS.get(selection.model_name, "surface_model_unroll")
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
    truth_dev = compute_truth_deviation(result, truth_page) if truth_page else None
    if truth_dev is not None:
        geom["truth_deviation"] = truth_dev
        isometric_dev = float(truth_dev["normalized"])
    else:
        isometric_dev = float(residuals[selection.model_name])
    geom["isometric_deviation"] = isometric_dev

    base["isometric_deviation"] = isometric_dev
    base["stages"] = {"geometry": geom}
    return result.image, base


def _rectify_curved(
    rgb, config, cues_before, curves, classification, truth_page, force_model=None
):
    """Curved-surface dispatch hook: T7 class -> T6 surface-model selection.

    The classifier has already decided the page is curved (smoothly_curved or
    creased); T6 evaluates cylinder -> cone -> general_developable (or honours
    ``--force-model``) and renders the selected model.
    """
    return _apply_curved_geometry(
        rgb,
        config,
        cues_before,
        curves,
        classification.as_log(),
        truth_page,
        force_model=force_model,
    )


def _page_extent(curves, rgb):
    height, width = rgb.shape[:2]
    if curves is not None:
        x0 = float(curves.x_left)
        x1 = float(curves.x_right)
        y0 = float(min(curves.y_top.min(), curves.y_bottom.min()))
        y1 = float(max(curves.y_top.max(), curves.y_bottom.max()))
        return x0, y0, x1, y1
    return 0.0, 0.0, float(width), float(height)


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


def _block_classifier_config(config):
    """Classifier config for a half-page block (block-level cues are weaker).

    A single crease side is only half as wide, so its baseline curvature and
    boundary height sag are smaller than on the full page; lower those two
    flat tolerances to the configured ``block_curvature_min`` scale.  The
    caller's config is not mutated.
    """
    ccfg = crease_cfg(config)
    block_cfg = copy.deepcopy(config) if isinstance(config, dict) else {}
    clf = dict(block_cfg.get("classifier") or {})
    curv_min = float(ccfg["block_curvature_min"])
    existing_curv = float(clf.get("curvature_zero_tol", 0.02))
    clf["curvature_zero_tol"] = min(existing_curv, curv_min)
    existing_sag = float(clf.get("boundary_sag_zero_tol", 0.005))
    clf["boundary_sag_zero_tol"] = min(existing_sag, curv_min / 3.0)
    block_cfg["classifier"] = clf
    return block_cfg


def _apply_crease_geometry(
    rgb,
    config,
    cues_before,
    curves,
    classification,
    crease_evidence,
    truth_page,
    backend=None,
):
    """T8 creased-page geometry: dual-evidence crease split, per-block
    classification and rectification, and stitching.

    Returns ``(output_rgb, record_fields)`` or ``None`` when the crease
    geometry cannot be built (caller falls back to the smoothly-curved path).
    """
    if curves is None or not isinstance(crease_evidence, dict):
        return None
    ridge = crease_evidence.get("ridge_line")
    if not isinstance(ridge, dict):
        return None
    crease_x = float(ridge.get("x_at_mid", ridge["point"][0]))
    if not np.isfinite(crease_x):
        return None
    height_img, width_img = rgb.shape[:2]
    x0_page, y0_page, x1_page, y1_page = _page_extent(curves, rgb)
    ccfg = crease_cfg(config)
    if crease_x <= x0_page or crease_x >= x1_page:
        return None
    area_total = max((x1_page - x0_page) * (y1_page - y0_page), 1e-9)
    left_frac = (crease_x - x0_page) * (y1_page - y0_page) / area_total
    right_frac = (x1_page - crease_x) * (y1_page - y0_page) / area_total
    min_area = float(ccfg["block_min_area_fraction"])
    if left_frac < min_area or right_frac < min_area:
        return None

    # Split along the crease line into two block rasters and re-run cues +
    # classification on each block independently.
    if backend is None:
        backend = get_backend(cfg=config)
    left_rgb, right_rgb, xi = _split_block_images(rgb, crease_x)
    block_cfg = _block_classifier_config(config)
    block_defs = [
        ("left", left_rgb, [x0_page, y0_page, crease_x, y1_page]),
        ("right", right_rgb, [crease_x, y0_page, x1_page, y1_page]),
    ]
    blocks_log = []
    for side, block_rgb, bbox in block_defs:
        block_cues, _ = _extract_cues(backend, block_rgb, config)
        block_curves = extract_boundary_curves(block_rgb, config)
        block_features = build_features(
            block_cues, block_curves, block_cfg, crease_evidence=None
        )
        block_cls = classify(block_features, block_cfg)
        if block_cls.deformation_class == "smoothly_curved":
            block_surface = "general_developable"
        elif block_cls.deformation_class == "creased":
            # A single crease side cannot itself be creased; treat as curved.
            block_surface = "general_developable"
        else:
            block_surface = None
        blocks_log.append(
            {
                "side": side,
                "bbox": [float(v) for v in bbox],
                "deformation_class": block_cls.deformation_class,
                "surface_model": block_surface,
                "confidence": float(block_cls.confidence),
                "curvature": float(
                    block_features.get("text_line_curvature_mean", 0.0)
                ),
                "boundary_height_sag": block_features.get("boundary_height_sag"),
                "classify": block_cls.as_log(),
            }
        )

    # Recover the vertical-ruling cross-section, split the flat arc length at
    # the crease column and rectify/stitch the two blocks.
    model, model_residual = build_crease_model(
        curves,
        int(width_img),
        int(height_img),
        int(width_img),
        cues=cues_before,
        config=config,
        center_x=crease_x,
    )
    if model is None:
        return None
    u_split = crease_split_u(model, crease_x)
    if u_split is None:
        return None
    stitched = rectify_crease_blocks(rgb, model, crease_x, u_split, config)
    if stitched is None:
        return None
    output_rgb, split_info = stitched
    for block_log, key in zip(blocks_log, ("left", "right")):
        block_log["output_columns"] = (
            [0, split_info["w_left"]]
            if key == "left"
            else [split_info["w_left"], int(model.width_out)]
        )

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
        mapping=model,
        model=model,
        curves=curves,
        remap_calls=int(split_info.get("remap_calls", 2)),
    )
    truth_dev = compute_truth_deviation(result, truth_page) if truth_page else None
    if truth_dev is not None:
        isometric_dev = float(truth_dev["normalized"])
    else:
        isometric_dev = float(model_residual)
    residuals = {"general_developable": float(model_residual)}
    geom = {
        "method": "crease_split_unroll",
        "dispatch": classification.as_log(),
        "surface_model": "general_developable",
        "crease_detection": crease_evidence,
        "crease_line": crease_line,
        "split": split_info,
        "blocks": blocks_log,
        "model_residuals": residuals,
        "isometric_deviation": isometric_dev,
        "remap_calls": int(split_info.get("remap_calls", 2)),
        "boundary": curves.summary(),
    }
    geom.update(model.diagnostics())
    if truth_dev is not None:
        geom["truth_deviation"] = truth_dev
    fields = {
        "flags": [],
        "deformation_class": "creased",
        "surface_model": "general_developable",
        "isometric_deviation": isometric_dev,
        "model_residuals": residuals,
        "boundary_quad_residual": None,
        "boundary_rectangularity": None,
        "crease_line": crease_line,
        "stages": {"geometry": geom},
    }
    return output_rgb, fields


def _apply_geometry(
    record,
    input_rgb,
    config,
    cues_before,
    classification,
    curves,
    truth_page=None,
    force_model=None,
    crease_evidence=None,
    backend=None,
):
    """Classifier-driven geometry dispatch (T7) over T6 surface models.

    * flat -> T3 planar homography
    * smoothly_curved -> curved branch (T6 surface-model selection)
    * creased -> T8 crease split, per-block classification/rectification, stitch
    * unclassified -> boundary homography fallback if a boundary is found,
      else pass-through; both carry ``low_confidence``.
    """
    rgb = np.asarray(input_rgb)
    cls = classification.deformation_class
    dispatch = classification.as_log()

    if cls == "creased":
        creased = _apply_crease_geometry(
            rgb,
            config,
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
        curved = _rectify_curved(
            rgb,
            config,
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
        output_rgb, fields = _apply_flat_geometry(rgb, config)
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
        curved = _rectify_curved(
            rgb,
            config,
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
        output_rgb, fields = _apply_flat_geometry(rgb, config)
        fields = dict(fields)
        fields["deformation_class"] = cls
        geom = dict(fields.get("stages", {}).get("geometry", {}))
        geom["dispatch"] = dispatch
        fields["stages"] = {"geometry": geom}
        return output_rgb, fields

    if cls == "unclassified":
        output_rgb, fields = _apply_flat_geometry(rgb, config)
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
    output_rgb, fields = _apply_flat_geometry(rgb, config)
    fields = dict(fields)
    fields["deformation_class"] = "flat"
    geom = dict(fields.get("stages", {}).get("geometry", {}))
    geom["dispatch"] = dispatch
    fields["stages"] = {"geometry": geom}
    return output_rgb, fields


def _mark_photometric_skipped(record: dict, reason: str) -> None:
    """Record that a page was not photometrically processed (passthrough/disabled)."""
    record["color_type"] = None
    record["photometric_flags"] = ["photometric_skipped"]
    record["stages"]["photometric"] = {"skipped": True, "reason": reason}


def _extract_cues(backend, rgb: np.ndarray, config):
    """Run a cue backend on an RGB page image (BGR is the internal convention)."""
    bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, :3][:, :, ::-1])
    try:
        return backend.extract(bgr, config), None
    except Exception as exc:  # best-effort: never break page output on cue failure
        return CueResult(backend=getattr(backend, "name", "unknown")), str(exc)


def _truth_pages(truth) -> dict:
    """Normalise a truth sidecar (path or dict) into {page_index: page}."""
    if truth is None:
        return {}
    if isinstance(truth, (str, Path)):
        from cassiopeia.synth import read_truth

        truth = read_truth(truth)
    if not isinstance(truth, dict):
        return {}
    out = {}
    for page in truth.get("pages", []) or []:
        if isinstance(page, dict) and "page_index" in page:
            out[int(page["page_index"])] = page
    return out


def _apply_cues(
    record, input_rgb, output_rgb, config, before_result=None, features=None
) -> None:
    """Compute before/after shape cues and quality scores for a raster page."""
    backend = get_backend(cfg=config)
    if before_result is not None:
        before, err_before = before_result
    else:
        before, err_before = _extract_cues(backend, input_rgb, config)
    after, err_after = _extract_cues(backend, output_rgb, config)

    quality_before = score_quality(before, config)
    quality_after = score_quality(after, config)

    record["shape_cues_used"] = before.shape_cues_used()
    record["cue_sufficiency"] = bool(before.cue_sufficiency)
    cues_summary = before.summary()
    cues_summary["after"] = after.summary()
    record["cues"] = cues_summary
    record["text_line_residual_before"] = before.text_line_residual
    record["text_line_residual_after"] = after.text_line_residual
    record["vertical_stroke_straightness"] = float(before.vertical_stroke_straightness)
    record["features"] = (
        dict(features) if features is not None else features_from_cues(before, config)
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


def process_page(
    in_doc,
    out_doc,
    page_index,
    config,
    page_size=None,
    jpeg_quality=None,
    demoire=False,
    truth_pages=None,
    force_model=None,
) -> dict:
    record = _new_record(page_index)
    page = in_doc[page_index]
    try:
        raster = extract_page_raster(in_doc, page, config["pdf"])
        has_text = bool(page.get_text().strip()) if raster is not None else False
    except Exception as exc:
        passthrough_page(out_doc, in_doc, page_index, page_size)
        record["flags"].append("corrupted")
        record["error"] = f"raster extraction failed: {exc}"
        _mark_photometric_skipped(record, "corrupted")
        return record
    if raster is None:
        passthrough_page(out_doc, in_doc, page_index, page_size)
        record["flags"].append("vector")
        _mark_photometric_skipped(record, "vector")
        return record

    if has_text:
        record["flags"].append("text_layer_dropped")

    input_width_pt = page.rect.width
    effective_dpi = raster.width / (input_width_pt / 72.0) if input_width_pt > 0 else 0.0
    record["image_width_px"] = raster.width
    record["image_height_px"] = raster.height
    record["effective_dpi"] = effective_dpi
    # PDF page boxes are stored as float32, so allow a tiny tolerance at the threshold.
    if effective_dpi < float(config["pdf"]["min_dpi"]) - 1e-3:
        record["flags"].append("low_resolution")

    # Probe cues on the input once; reused for the T7 classifier features and
    # for the before-cues stage (after cues are computed on the output).
    backend = get_backend(cfg=config)
    before_result = _extract_cues(backend, raster.rgb, config)
    truth_page = None
    if truth_pages:
        truth_page = truth_pages.get(int(page_index))

    # T7 rule-based classifier: pure function of the extracted input cues and
    # boundary height-sag signal; drives the geometry dispatch below.
    curves = extract_boundary_curves(raster.rgb, config)
    # T8 dual-evidence crease detection (ridge line + curvature sign change),
    # computed once per page and recorded in the classifier features/stages.
    crease_evidence = detect_crease_evidence(
        raster.rgb, before_result[0], config
    )
    features = build_features(
        before_result[0], curves, config, crease_evidence=crease_evidence
    )
    classification = classify(features, config)
    record["confidence"] = classification.confidence
    record["stages"]["classify"] = classification.as_log()
    record["stages"]["crease_detection"] = crease_evidence

    # Classifier-driven geometry dispatch: flat -> homography, smoothly_curved
    # -> curved branch, creased -> crease split/block/stitch, unclassified ->
    # homography fallback or pass-through with low_confidence.
    output_rgb, geometry_fields = _apply_geometry(
        record,
        raster.rgb,
        config,
        before_result[0],
        classification,
        curves,
        truth_page=truth_page,
        force_model=force_model,
        crease_evidence=crease_evidence,
        backend=backend,
    )
    record["flags"].extend(geometry_fields.get("flags", []))
    record["deformation_class"] = geometry_fields.get("deformation_class")
    record["surface_model"] = geometry_fields.get("surface_model")
    record["isometric_deviation"] = geometry_fields.get("isometric_deviation")
    record["model_residuals"] = geometry_fields.get("model_residuals", {})
    record["crease_line"] = geometry_fields.get("crease_line")
    record["boundary_quad_residual"] = geometry_fields.get("boundary_quad_residual")
    record["boundary_rectangularity"] = geometry_fields.get(
        "boundary_rectangularity"
    )
    record["stages"]["geometry"] = geometry_fields["stages"]["geometry"]

    width_pt, height_pt = _output_page_size(page, page_size)
    record["output_page_size_pt"] = [width_pt, height_pt]
    _apply_cues(
        record,
        raster.rgb,
        output_rgb,
        config,
        before_result=before_result,
        features=features,
    )

    # T9 photometric stage runs right before the PDF page is written and
    # never changes pixel dimensions or page geometry.
    photometric_cfg = config.get("photometric", {})
    if photometric_cfg.get("enabled", True):
        photo_result = process_photometric(
            output_rgb,
            photometric_cfg,
            demoire=demoire,
            jpeg_quality=jpeg_quality,
        )
        write_photometric_page(out_doc, photo_result, width_pt, height_pt)
        record["color_type"] = photo_result.color_type
        record["photometric_flags"] = photo_result.flags
        record["stages"]["photometric"] = photo_result.stats
    else:
        write_image_page(out_doc, output_rgb, width_pt, height_pt)
        _mark_photometric_skipped(record, "disabled")
    return record


def rectify_pdf(
    input_path,
    output_path,
    log_path,
    config,
    page_size=None,
    jpeg_quality=None,
    demoire=False,
    truth=None,
    force_model=None,
) -> list[dict]:
    truth_pages = _truth_pages(truth)
    in_doc = pymupdf.open(str(input_path))
    out_doc = pymupdf.open()
    records = []
    try:
        for page_index in range(len(in_doc)):
            started = time.perf_counter()
            record = process_page(
                in_doc,
                out_doc,
                page_index,
                config,
                page_size,
                jpeg_quality=jpeg_quality,
                demoire=demoire,
                truth_pages=truth_pages,
                force_model=force_model,
            )
            record["processing_time_ms"] = (time.perf_counter() - started) * 1000.0
            if record.get("output_page_size_pt") is None:
                out_rect = out_doc[len(out_doc) - 1].mediabox
                record["output_page_size_pt"] = [out_rect.width, out_rect.height]
            records.append(record)
        out_doc.save(str(output_path))
    finally:
        out_doc.close()
        in_doc.close()
    write_jsonl(log_path, records)
    return records
