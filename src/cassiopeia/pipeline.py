"""Per-page rectification pipeline orchestration."""

from __future__ import annotations

import time

import numpy as np
import pymupdf

from cassiopeia.cues import (
    CueResult,
    features_from_cues,
    get_backend,
    score_quality,
)
from cassiopeia.geom import detect_page_boundary, rectify_flat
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
        "boundary_quad_residual": None,
        "boundary_rectangularity": None,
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


def _apply_geometry(rgb, config):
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


def _apply_cues(record, input_rgb, output_rgb, config) -> None:
    """Compute before/after shape cues and quality scores for a raster page."""
    backend = get_backend(cfg=config)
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
    record["features"] = features_from_cues(before, config)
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

    # T3 geometry stage: planar homography rectification (unconditional on
    # raster pages until the T7 classifier dispatches deformation classes).
    output_rgb, geometry_fields = _apply_geometry(raster.rgb, config)
    record["flags"].extend(geometry_fields.pop("flags"))
    record["deformation_class"] = geometry_fields["deformation_class"]
    record["boundary_quad_residual"] = geometry_fields["boundary_quad_residual"]
    record["boundary_rectangularity"] = geometry_fields["boundary_rectangularity"]
    record["stages"]["geometry"] = geometry_fields["stages"]["geometry"]

    width_pt, height_pt = _output_page_size(page, page_size)
    record["output_page_size_pt"] = [width_pt, height_pt]
    _apply_cues(record, raster.rgb, output_rgb, config)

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
) -> list[dict]:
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
