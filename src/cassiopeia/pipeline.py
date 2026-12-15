"""Per-page rectification pipeline orchestration."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pymupdf

from cassiopeia.cues import (
    CueResult,
    features_from_cues,
    get_backend,
    score_quality,
)
from cassiopeia.geom.unroll import (
    compute_truth_deviation,
    extract_boundary_curves,
    provisional_curved_signals,
    unroll_cylinder,
)
from cassiopeia.logging_jsonl import write_jsonl
from cassiopeia.pdf_io import extract_page_raster, passthrough_page, write_image_page


def _output_page_size(page, page_size):
    if page_size is not None:
        return page_size
    rect = page.mediabox
    return (rect.width, rect.height)


def _new_record(page_index: int) -> dict:
    return {
        "page_index": page_index,
        "flags": [],
        "error": None,
        "image_width_px": None,
        "image_height_px": None,
        "effective_dpi": None,
        "output_page_size_pt": None,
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
        # T5 geometry / surface-model fields (keys present on every page).
        "deformation_class": None,
        "surface_model": None,
        "isometric_deviation": None,
        "model_residuals": {},
    }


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


def _apply_geometry(record, input_rgb, config, cues_before, truth_page=None):
    """T5 provisional geometry dispatch: cylinder unroll for curved pages.

    Returns the raster to write.  Flat/unknown pages pass through untouched;
    the T3/T7 stages replace this provisional decision later.
    """
    rgb = np.asarray(input_rgb)
    stages = record.get("stages")
    if not isinstance(stages, dict):
        stages = {}
    curves = extract_boundary_curves(rgb, config)
    signals = provisional_curved_signals(cues_before, curves, config)
    if not signals["curved"]:
        stages["geometry"] = {"method": "identity", "dispatch": signals}
        record["stages"] = stages
        return rgb

    # Provisional rule: everything judged non-planar goes to the cylinder
    # unroller (surface-model selection is deferred to T6 / T7).
    if cues_before is not None and not bool(cues_before.cue_sufficiency):
        record["flags"].append("unfold_skipped")
        record["deformation_class"] = "smoothly_curved"
        record["surface_model"] = "cylinder"
        record["model_residuals"] = {"cylinder": None}
        stages["geometry"] = {
            "method": "cylinder_unroll_skipped",
            "reason": "cue_sufficiency false",
            "dispatch": signals,
            "boundary": curves.summary() if curves is not None else None,
        }
        record["stages"] = stages
        return rgb

    result = unroll_cylinder(rgb, config, cues=cues_before, curves=curves)
    if result is None:
        stages["geometry"] = {
            "method": "cylinder_unroll_failed",
            "dispatch": signals,
            "boundary": curves.summary() if curves is not None else None,
        }
        record["stages"] = stages
        return rgb

    geom = {"method": "cylinder_unroll", "dispatch": signals}
    geom.update(result.model.diagnostics())
    geom["boundary"] = result.curves.summary()
    truth_dev = compute_truth_deviation(result, truth_page) if truth_page else None
    if truth_dev is not None:
        geom["truth_deviation"] = truth_dev
        isometric_dev = float(truth_dev["normalized"])
    else:
        isometric_dev = float(result.model.fit_rms_normalized)
    geom["isometric_deviation"] = isometric_dev

    record["deformation_class"] = "smoothly_curved"
    record["surface_model"] = "cylinder"
    record["isometric_deviation"] = isometric_dev
    record["model_residuals"] = {
        "cylinder": float(result.model.fit_rms_normalized),
        "cylinder_fit_rms_px": float(result.model.fit_rms_px),
    }
    stages["geometry"] = geom
    record["stages"] = stages
    return result.image


def _apply_cues(record, input_rgb, output_rgb, config, before_result=None) -> None:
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
    in_doc, out_doc, page_index, config, page_size=None, truth_pages=None, force_model=None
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
        return record
    if raster is None:
        passthrough_page(out_doc, in_doc, page_index, page_size)
        record["flags"].append("vector")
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

    width_pt, height_pt = _output_page_size(page, page_size)
    # Probe cues on the input once; reused for the dispatch decision and for
    # the before-cues stage (the after cues are always recomputed on output).
    backend = get_backend(cfg=config)
    before_result = _extract_cues(backend, raster.rgb, config)
    truth_page = None
    if truth_pages:
        truth_page = truth_pages.get(int(page_index))
    # Geometry stage: provisional T5 cylinder dispatch for non-planar pages.
    output_rgb = _apply_geometry(
        record, raster.rgb, config, before_result[0], truth_page=truth_page
    )
    write_image_page(out_doc, output_rgb, width_pt, height_pt)
    record["output_page_size_pt"] = [width_pt, height_pt]
    _apply_cues(record, raster.rgb, output_rgb, config, before_result=before_result)
    return record


def rectify_pdf(
    input_path, output_path, log_path, config, page_size=None, truth=None, force_model=None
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
