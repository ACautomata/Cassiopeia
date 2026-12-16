"""Acceptance report generation for the T10 end-to-end regression (issue #12).

The generator drives the real CLI on a six-family mixed synthetic PDF with the
built-in default configuration (no ``--config``), then analyses the rectified
PDF, JSONL log and synthetic truth sidecar and writes a deterministic JSON
report plus a human-readable Markdown summary.

Criteria checked (all targets live in :data:`cassiopeia.config.DEFAULT_CONFIG`
under the ``acceptance`` section):

* 1:1 page count between input/rectified PDFs and the JSONL log, with log
  ``page_index`` values in input order;
* isometric deviation within tolerance on at least 95% of pages (curved and
  creased pages use the logged truth-based ``isometric_deviation``; flat pages
  cannot log ``isometric_deviation`` and are measured from the logged quad plus
  the truth deformation field, normalised by the output diagonal);
* deformation-class accuracy >= 95% against the truth family mapping;
* rectification quality score ``after > before`` on every page;
* per-page log field completeness against the the v1 per-page JSONL log schema (spec issue #2), including
  class-conditional fields;
* sample-PDF 20-page manual spot-check record (recorded as TODO when no sample
  PDF is supplied).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pymupdf

from cassiopeia.config import ConfigLoader

REPORT_KIND = "cassiopeia-acceptance-report"
REPORT_SCHEMA_VERSION = 1

FAMILIES = (
    "similarity",
    "homography",
    "cylinder",
    "cone",
    "general_developable",
    "crease",
)
EXPECTED_CLASS_BY_FAMILY = {
    "similarity": "flat",
    "homography": "flat",
    "cylinder": "smoothly_curved",
    "cone": "smoothly_curved",
    "general_developable": "smoothly_curved",
    "crease": "creased",
}
DEFORMATION_CLASSES = ("flat", "smoothly_curved", "creased", "unclassified")
MODEL_NAMES = ("cylinder", "cone", "general_developable")

# the v1 per-page JSONL log schema (spec issue #2) fields, present on every page record.
REQUIRED_LOG_FIELDS = (
    "page_index",
    "flags",
    "deformation_class",
    "confidence",
    "surface_model",
    "model_residuals",
    "shape_cues_used",
    "cue_sufficiency",
    "cues",
    "features",
    "text_line_residual_before",
    "text_line_residual_after",
    "vertical_stroke_straightness",
    "boundary_quad_residual",
    "boundary_rectangularity",
    "quality_score",
    "quality_score_before",
    "quality_score_after",
    "isometric_deviation",
    "crease_line",
    "color_type",
    "photometric_flags",
    "stages",
    "error",
    "processing_time_ms",
)
REQUIRED_FEATURE_KEYS = (
    "boundary_quad_residual",
    "boundary_rectangularity",
    "boundary_found",
    "boundary_height_sag",
    "boundary_kink_residual",
    "text_line_curvature_mean",
    "text_line_curvature_abs_mean",
    "text_line_curvature_sign_consistency",
    "vertical_stroke_straightness",
    "cue_sufficiency",
    "ridge_present",
    "ridge_strength",
    "ridge_contrast",
    "ridge_support",
    "ridge_x",
    "curvature_sign_change",
    "curvature_left",
    "curvature_right",
    "sign_left",
    "sign_right",
)
ALLOWED_FLAGS = frozenset(
    {
        "vector",
        "text_layer_dropped",
        "low_resolution",
        "corrupted",
        "low_confidence",
        "boundary_not_found",
        "unfold_skipped",
        "crease_fallback",
        "demoire_applied",
        "photometric_skipped",
    }
)
REQUIRED_STAGES = ("classify", "geometry", "cues_before", "cues_after")
SAMPLE_CHECKLIST_FIELDS = (
    "text_stretched",
    "lines_still_curved",
    "page_cropped",
    "notes",
)


class NumericValue:
    """Coercion and range predicates for numeric report fields."""

    @staticmethod
    def as_float(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @classmethod
    def is_number(cls, value) -> bool:
        return cls.as_float(value) is not None

    @classmethod
    def is_unit(cls, value) -> bool:
        number = cls.as_float(value)
        return number is not None and 0.0 <= number <= 1.0


class FlatTruthDeviation:
    """Truth-normalised geometric deviation of a planar (quad) rectification.

    Flat pages do not log ``isometric_deviation``; their truth deviation is
    computed by mapping the truth deformation-field points through the logged
    quad -> output-rectangle homography and comparing with the expected source
    grid, with the RMS error normalised by the output diagonal (the same
    normalisation as the curved ``isometric_deviation``).
    """

    def compute(self, record, truth_page):
        if not isinstance(truth_page, dict):
            return None
        field = truth_page.get("deformation_field")
        stages = record.get("stages")
        geometry = stages.get("geometry") if isinstance(stages, dict) else None
        quad = geometry.get("quad") if isinstance(geometry, dict) else None
        if not isinstance(field, dict):
            return None
        if not (isinstance(quad, list) and len(quad) == 4):
            return None
        try:
            grid_u = np.asarray(field["grid_u"], dtype=float)
            grid_v = np.asarray(field["grid_v"], dtype=float)
            grid_x = np.asarray(field["grid_x"], dtype=float)
            grid_y = np.asarray(field["grid_y"], dtype=float)
            quad = np.asarray(quad, dtype=float)
        except (KeyError, TypeError, ValueError):
            return None
        if grid_x.shape != (len(grid_v), len(grid_u)) or grid_y.shape != grid_x.shape:
            return None
        if quad.shape != (4, 2):
            return None
        width = NumericValue.as_float(record.get("image_width_px"))
        height = NumericValue.as_float(record.get("image_height_px"))
        truth_w = NumericValue.as_float(truth_page.get("width_px"))
        truth_h = NumericValue.as_float(truth_page.get("height_px"))
        if width is None or width <= 0.0:
            width = truth_w
        if height is None or height <= 0.0:
            height = truth_h
        if truth_w is None or truth_w <= 0.0:
            truth_w = width
        if truth_h is None or truth_h <= 0.0:
            truth_h = height
        if not (width and height and truth_w and truth_h):
            return None
        dst = np.asarray(
            [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=float
        )
        try:
            matrix = self._homography_from_quad(quad, dst)
        except np.linalg.LinAlgError:
            return None
        U_true, V_true = np.meshgrid(grid_u, grid_v)
        expected_u = U_true * (width / truth_w)
        expected_v = V_true * (height / truth_h)
        denom = matrix[2, 0] * grid_x + matrix[2, 1] * grid_y + matrix[2, 2]
        if np.any(np.abs(denom) < 1e-12):
            return None
        out_u = (matrix[0, 0] * grid_x + matrix[0, 1] * grid_y + matrix[0, 2]) / denom
        out_v = (matrix[1, 0] * grid_x + matrix[1, 1] * grid_y + matrix[1, 2]) / denom
        err = np.hypot(out_u - expected_u, out_v - expected_v)
        return float(np.sqrt(np.mean(err**2)) / math.hypot(width, height))

    @staticmethod
    def _homography_from_quad(src, dst):
        rows = []
        rhs = []
        for (x, y), (u, v) in zip(src, dst):
            rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
            rhs.append(u)
            rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
            rhs.append(v)
        h = np.linalg.solve(
            np.asarray(rows, dtype=float), np.asarray(rhs, dtype=float)
        )
        return np.array(
            [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=float
        )


class LogRecordValidator:
    """Validate one per-page JSONL log record against the v1 log schema."""

    def validate(self, record, *, truth_available=False, photometric_enabled=True):
        """Return a list of log-schema errors for one per-page record.

        Checks every the v1 per-page JSONL log schema field, the nested feature/stage fields
        used by the classifier and geometry dispatch, and the class-conditional
        fields (surface model, model residuals, crease line, truth deviation).
        """
        errors = []
        if not isinstance(record, dict):
            return ["record is not a JSON object"]
        missing = [key for key in REQUIRED_LOG_FIELDS if key not in record]
        if missing:
            return [f"missing field: {key}" for key in missing]

        page_index = record["page_index"]
        if (
            isinstance(page_index, bool)
            or not isinstance(page_index, int)
            or page_index < 0
        ):
            errors.append("page_index must be a non-negative integer")

        flags = record["flags"]
        if not isinstance(flags, list) or any(
            not isinstance(item, str) for item in flags
        ):
            errors.append("flags must be a list of strings")
        elif any(item not in ALLOWED_FLAGS for item in flags):
            errors.append("flags contain an unknown flag")

        deformation_class = record["deformation_class"]
        if deformation_class not in DEFORMATION_CLASSES:
            errors.append("deformation_class is not a known class")
        if not NumericValue.is_unit(record["confidence"]):
            errors.append("confidence must be numeric in [0, 1]")
        if not isinstance(record["shape_cues_used"], list):
            errors.append("shape_cues_used must be a list")
        if record["cue_sufficiency"] is not None and not isinstance(
            record["cue_sufficiency"], bool
        ):
            errors.append("cue_sufficiency must be boolean or null")
        if record["cues"] is not None and not isinstance(record["cues"], dict):
            errors.append("cues must be an object or null")

        features = record["features"]
        if not isinstance(features, dict):
            errors.append("features must be an object")
        else:
            for key in REQUIRED_FEATURE_KEYS:
                if key not in features:
                    errors.append(f"features missing key: {key}")

        for key in ("text_line_residual_before", "text_line_residual_after"):
            value = record[key]
            if value is not None and (
                not NumericValue.is_number(value) or float(value) < 0.0
            ):
                errors.append(f"{key} must be non-negative numeric or null")
        if not NumericValue.is_unit(record["vertical_stroke_straightness"]):
            errors.append("vertical_stroke_straightness must be numeric in [0, 1]")
        value = record["boundary_quad_residual"]
        if value is not None and (
            not NumericValue.is_number(value) or float(value) < 0.0
        ):
            errors.append("boundary_quad_residual must be non-negative numeric or null")
        value = record["boundary_rectangularity"]
        if value is not None and not NumericValue.is_unit(value):
            errors.append(
                "boundary_rectangularity must be numeric in [0, 1] or null"
            )
        for key in ("quality_score", "quality_score_before", "quality_score_after"):
            if not NumericValue.is_unit(record[key]):
                errors.append(f"{key} must be numeric in [0, 1]")
        if NumericValue.is_unit(record["quality_score"]) and NumericValue.is_unit(
            record["quality_score_after"]
        ):
            if float(record["quality_score"]) != float(record["quality_score_after"]):
                errors.append("quality_score must equal quality_score_after")

        isometric_deviation = record["isometric_deviation"]
        if isometric_deviation is not None and (
            not NumericValue.is_number(isometric_deviation)
            or float(isometric_deviation) < 0.0
        ):
            errors.append("isometric_deviation must be non-negative numeric or null")

        crease_line = record["crease_line"]
        if crease_line is not None:
            if not isinstance(crease_line, dict):
                errors.append("crease_line must be an object or null")
            else:
                for key in ("point", "direction", "x_at_mid", "blocks"):
                    if key not in crease_line:
                        errors.append(f"crease_line missing key: {key}")
                blocks = crease_line.get("blocks")
                if not isinstance(blocks, list):
                    errors.append("crease_line.blocks must be a list")
                elif len(blocks) != 2:
                    errors.append("crease_line.blocks must contain two blocks")

        if not isinstance(record["model_residuals"], dict):
            errors.append("model_residuals must be an object")
        surface_model = record["surface_model"]
        if surface_model is not None and surface_model not in MODEL_NAMES:
            errors.append("surface_model is not a known model")
        if record["color_type"] not in (None, "monochrome", "color"):
            errors.append("color_type must be monochrome, color or null")
        photometric_flags = record["photometric_flags"]
        if not isinstance(photometric_flags, list) or any(
            not isinstance(item, str) for item in photometric_flags
        ):
            errors.append("photometric_flags must be a list of strings")
        if record["error"] is not None and not isinstance(record["error"], str):
            errors.append("error must be a string or null")
        if (
            not NumericValue.is_number(record["processing_time_ms"])
            or float(record["processing_time_ms"]) < 0.0
        ):
            errors.append("processing_time_ms must be non-negative numeric")

        stages = record["stages"]
        if not isinstance(stages, dict):
            errors.append("stages must be an object")
        else:
            required_stages = list(REQUIRED_STAGES)
            if photometric_enabled:
                required_stages.append("photometric")
            for key in required_stages:
                if key not in stages:
                    errors.append(f"stages missing key: {key}")
                elif not isinstance(stages[key], dict):
                    errors.append(f"stages.{key} must be an object")
            classify_stage = stages.get("classify")
            if isinstance(classify_stage, dict):
                if classify_stage.get("deformation_class") != deformation_class:
                    errors.append(
                        "stages.classify.deformation_class does not match deformation_class"
                    )

        residuals = record["model_residuals"]
        if deformation_class == "flat":
            if surface_model is not None:
                errors.append("flat page must not declare a surface_model")
            if crease_line is not None:
                errors.append("flat page must not declare a crease_line")
        elif deformation_class == "smoothly_curved":
            if surface_model not in MODEL_NAMES:
                errors.append("smoothly_curved page requires a surface_model")
            if crease_line is not None:
                errors.append("smoothly_curved page must not declare a crease_line")
            if isinstance(residuals, dict):
                for model in MODEL_NAMES:
                    value = residuals.get(model)
                    if not NumericValue.is_number(value) or float(value) < 0.0:
                        errors.append(f"model_residuals missing numeric {model}")
            if truth_available and isometric_deviation is None:
                errors.append(
                    "smoothly_curved page with truth missing isometric_deviation"
                )
        elif deformation_class == "creased":
            if surface_model is not None:
                errors.append(
                    "creased page must not declare a top-level surface_model"
                )
            if crease_line is None:
                errors.append("creased page requires a crease_line")
            elif isinstance(crease_line.get("blocks"), list):
                for block in crease_line["blocks"]:
                    if not isinstance(block, dict):
                        errors.append("crease_line.blocks entries must be objects")
                        continue
                    block_class = block.get("deformation_class")
                    if block_class not in DEFORMATION_CLASSES:
                        errors.append(
                            "crease_line block deformation_class is not a known class"
                        )
                    block_model = block.get("surface_model")
                    if block_model is not None and block_model not in MODEL_NAMES:
                        errors.append(
                            "crease_line block surface_model is not a known model"
                        )
                    elif (
                        block_class == "smoothly_curved"
                        and block_model not in MODEL_NAMES
                    ):
                        errors.append(
                            "smoothly_curved crease_line block requires a surface_model"
                        )
                    block_residuals = block.get("model_residuals")
                    if block_residuals is not None and not isinstance(
                        block_residuals, dict
                    ):
                        errors.append(
                            "crease_line block model_residuals must be an object"
                        )
            if isinstance(residuals, dict):
                for name, value in residuals.items():
                    if name not in MODEL_NAMES:
                        errors.append("model_residuals contains an unknown model")
                    elif not NumericValue.is_number(value) or float(value) < 0.0:
                        errors.append(f"model_residuals missing numeric {name}")
            if truth_available and isometric_deviation is None:
                errors.append("creased page with truth missing isometric_deviation")
        return errors


class IsometricDeviationResolver:
    """Resolve one page's normalised isometric deviation and tolerance."""

    def __init__(self, config) -> None:
        self.config = config
        self.flat_deviation = FlatTruthDeviation()

    def resolve(self, record, truth_page):
        deformation_class = record.get("deformation_class")
        if deformation_class == "creased":
            tolerance = float(self.config["crease"]["truth_deviation_tolerance"])
        else:
            tolerance = float(self.config["geometry"]["isometric_tolerance"])
        logged = NumericValue.as_float(record.get("isometric_deviation"))
        if logged is not None and logged >= 0.0:
            return {"value": logged, "source": "logged", "tolerance": tolerance}
        if deformation_class == "flat":
            deviation = self.flat_deviation.compute(record, truth_page)
            if deviation is not None:
                return {
                    "value": deviation,
                    "source": "truth_quad",
                    "tolerance": tolerance,
                }
        return {"value": None, "source": "none", "tolerance": tolerance}


class LogRecordReader:
    """Read per-page JSONL log records from disk."""

    def read(self, log_path):
        records = []
        with Path(log_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records


class PdfPageCounter:
    """Count pages in a PDF file."""

    def count(self, pdf_path):
        doc = pymupdf.open(str(pdf_path))
        try:
            return len(doc)
        finally:
            doc.close()


class SampleSpotCheck:
    """Record the sample-PDF manual spot-check section of the report."""

    def build(self, sample_pdf, target_pages):
        target_pages = int(target_pages)
        if sample_pdf is None:
            return {
                "provided": False,
                "path": None,
                "page_count": None,
                "target_pages": target_pages,
                "sampled_pages": [],
                "status": "todo",
                "todo": (
                    "Sample PDF not provided: perform a manual %d-page visual "
                    "spot-check (no visible degradation: stretched text, curved "
                    "text lines, cropped pages) once a sample PDF is available."
                    % target_pages
                ),
                "checklist": [],
            }
        sample_path = Path(sample_pdf)
        if not sample_path.is_file():
            raise ValueError(f"sample PDF not found: {sample_pdf}")
        page_count = PdfPageCounter().count(sample_path)
        if page_count <= target_pages:
            sampled = list(range(page_count))
        elif target_pages <= 1:
            sampled = [0] if page_count else []
        else:
            sampled = sorted(
                {
                    int(round(i * (page_count - 1) / (target_pages - 1)))
                    for i in range(target_pages)
                }
            )
        checklist = []
        for page_index in sampled:
            entry = {"page_index": page_index}
            for field in SAMPLE_CHECKLIST_FIELDS:
                entry[field] = None
            checklist.append(entry)
        return {
            "provided": True,
            "path": sample_path.name,
            "page_count": page_count,
            "target_pages": target_pages,
            "sampled_pages": sampled,
            "status": "pending_manual_spot_check",
            "todo": (
                "Manual visual spot-check of the sampled pages: confirm no visible "
                "degradation (stretched text, still-curved lines, cropped pages)."
            ),
            "checklist": checklist,
        }


class AcceptanceReportBuilder:
    """Analyse acceptance artifacts and return the deterministic report dict."""

    def __init__(
        self,
        input_pdf,
        output_pdf,
        log_path,
        truth_path,
        *,
        sample_pdf=None,
        config=None,
    ) -> None:
        self.input_pdf = input_pdf
        self.output_pdf = output_pdf
        self.log_path = log_path
        self.truth_path = truth_path
        self.sample_pdf = sample_pdf
        self.config = config

    def build(self):
        config = self.config
        if config is None:
            config = ConfigLoader.load()
        input_pdf = Path(self.input_pdf)
        output_pdf = Path(self.output_pdf)
        log_path = Path(self.log_path)
        truth_path = Path(self.truth_path)
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        truth_pages = truth.get("pages", [])
        log_records = LogRecordReader().read(log_path)
        page_counter = PdfPageCounter()
        input_pages = page_counter.count(input_pdf)
        output_pages = page_counter.count(output_pdf)

        acceptance_cfg = config.get("acceptance", {})
        target_iso_ratio = float(
            acceptance_cfg.get("min_isometric_deviation_ratio", 0.95)
        )
        target_accuracy = float(
            acceptance_cfg.get("min_classification_accuracy", 0.95)
        )
        target_quality_ratio = float(
            acceptance_cfg.get("min_quality_improvement_ratio", 1.0)
        )
        sample_target_pages = int(acceptance_cfg.get("sample_spot_check_pages", 20))
        photometric_enabled = bool(
            config.get("photometric", {}).get("enabled", True)
        )

        truth_by_index = {}
        for position, page in enumerate(truth_pages):
            if isinstance(page, dict):
                truth_by_index.setdefault(page.get("page_index", position), page)

        total_pages = max(
            input_pages, output_pages, len(log_records), len(truth_pages)
        )
        pages = []
        validator = LogRecordValidator()
        iso_resolver = IsometricDeviationResolver(config)
        for index in range(total_pages):
            record = log_records[index] if index < len(log_records) else None
            truth_page = truth_by_index.get(index)
            if truth_page is None and index < len(truth_pages):
                truth_page = truth_pages[index]
            truth_family = (
                truth_page.get("family") if isinstance(truth_page, dict) else None
            )
            expected_class = EXPECTED_CLASS_BY_FAMILY.get(truth_family)
            if not isinstance(record, dict):
                record = {}
            predicted_class = record.get("deformation_class")
            classification_correct = (
                expected_class is not None and predicted_class == expected_class
            )
            page_index_ok = (
                isinstance(record.get("page_index"), int)
                and not isinstance(record.get("page_index"), bool)
                and record.get("page_index") == index
            )
            iso = iso_resolver.resolve(record, truth_page)
            iso_within = iso["value"] is not None and iso["value"] <= iso["tolerance"]
            qb = NumericValue.as_float(record.get("quality_score_before"))
            qa = NumericValue.as_float(record.get("quality_score_after"))
            quality_improved = qb is not None and qa is not None and qa > qb
            quality_delta = (
                (qa - qb) if (qa is not None and qb is not None) else None
            )
            if record:
                log_errors = validator.validate(
                    record,
                    truth_available=truth_page is not None,
                    photometric_enabled=photometric_enabled,
                )
            else:
                log_errors = ["missing log record"]
            if not page_index_ok and record:
                log_errors = log_errors + [
                    f"page_index mismatch: expected {index}, got {record.get('page_index')!r}"
                ]
            pages.append(
                {
                    "page_index": index,
                    "truth_family": truth_family,
                    "expected_class": expected_class,
                    "predicted_class": predicted_class,
                    "classification_correct": classification_correct,
                    "surface_model": record.get("surface_model"),
                    "isometric_deviation": iso["value"],
                    "isometric_source": iso["source"],
                    "isometric_tolerance": iso["tolerance"],
                    "isometric_within_tolerance": iso_within,
                    "quality_score_before": qb,
                    "quality_score_after": qa,
                    "quality_delta": quality_delta,
                    "quality_improved": quality_improved,
                    "page_index_ok": page_index_ok,
                    "log_complete": not log_errors,
                    "log_errors": log_errors,
                    "flags": list(record.get("flags", []))
                    if isinstance(record.get("flags"), list)
                    else [],
                }
            )

        page_index_in_order = (
            total_pages > 0
            and len(log_records) == total_pages
            and all(page["page_index_ok"] for page in pages)
        )
        page_count_passed = (
            input_pages == output_pages == len(log_records) == len(truth_pages)
            and total_pages > 0
            and page_index_in_order
        )

        iso_within_count = sum(
            1 for page in pages if page["isometric_within_tolerance"]
        )
        iso_ratio = iso_within_count / total_pages if total_pages else 0.0
        iso_passed = iso_ratio >= target_iso_ratio

        class_correct = sum(1 for page in pages if page["classification_correct"])
        class_accuracy = class_correct / total_pages if total_pages else 0.0
        classification_passed = class_accuracy >= target_accuracy

        quality_improved = sum(1 for page in pages if page["quality_improved"])
        quality_ratio = quality_improved / total_pages if total_pages else 0.0
        quality_passed = quality_ratio >= target_quality_ratio

        complete_pages = sum(1 for page in pages if page["log_complete"])
        completeness_ratio = complete_pages / total_pages if total_pages else 0.0
        completeness_passed = total_pages > 0 and complete_pages == total_pages

        error_counts = {}
        for page in pages:
            for error in page["log_errors"]:
                error_counts[error] = error_counts.get(error, 0) + 1
        error_counts = {key: error_counts[key] for key in sorted(error_counts)}

        confusion = {}
        for page in pages:
            expected = page["expected_class"] or "unknown"
            predicted = page["predicted_class"] or "none"
            confusion.setdefault(expected, {})
            confusion[expected][predicted] = (
                confusion[expected].get(predicted, 0) + 1
            )

        criteria = {
            "page_count_1to1": page_count_passed,
            "isometric_deviation_within_tolerance": iso_passed,
            "classification_accuracy": classification_passed,
            "quality_improved_every_page": quality_passed,
            "log_schema_complete": completeness_passed,
        }

        quality_deltas = [
            page["quality_delta"]
            for page in pages
            if page["quality_delta"] is not None
        ]

        family_order = list(truth.get("families") or [])
        for family in FAMILIES:
            if family not in family_order:
                family_order.append(family)
        for page in pages:
            family = page["truth_family"]
            if family and family not in family_order:
                family_order.append(family)
        per_family = {}
        for family in family_order:
            family_pages = [
                page for page in pages if page["truth_family"] == family
            ]
            if not family_pages:
                continue
            count = len(family_pages)
            fam_correct = sum(
                1 for page in family_pages if page["classification_correct"]
            )
            fam_iso = sum(
                1 for page in family_pages if page["isometric_within_tolerance"]
            )
            fam_quality = sum(
                1 for page in family_pages if page["quality_improved"]
            )
            fam_complete = sum(1 for page in family_pages if page["log_complete"])
            deviations = [
                page["isometric_deviation"]
                for page in family_pages
                if page["isometric_deviation"] is not None
            ]
            per_family[family] = {
                "expected_class": EXPECTED_CLASS_BY_FAMILY.get(family),
                "pages": count,
                "classification_correct": fam_correct,
                "classification_accuracy": fam_correct / count,
                "isometric_within": fam_iso,
                "isometric_within_ratio": fam_iso / count,
                "quality_improved": fam_quality,
                "quality_improved_ratio": fam_quality / count,
                "log_complete": fam_complete,
                "log_complete_ratio": fam_complete / count,
                "mean_isometric_deviation": self._mean(deviations),
                "max_isometric_deviation": max(deviations) if deviations else None,
            }

        contents = sorted(
            {
                str(page.get("content"))
                for page in truth_pages
                if isinstance(page, dict) and page.get("content") is not None
            }
        )
        content_value = (
            contents[0] if len(contents) == 1 else (contents if contents else None)
        )
        report = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "kind": REPORT_KIND,
            "parameters": {
                "pages": len(truth_pages),
                "seed": truth.get("seed"),
                "families": list(truth.get("families") or []),
                "content": content_value,
                "config": "default",
            },
            "artifacts": {
                "input": input_pdf.name,
                "output": output_pdf.name,
                "log": log_path.name,
                "truth": truth_path.name,
            },
            "acceptance": {
                "criteria": criteria,
                "passed": all(criteria.values()),
                "page_count": {
                    "input": input_pages,
                    "output": output_pages,
                    "log_lines": len(log_records),
                    "truth_pages": len(truth_pages),
                    "page_index_in_order": page_index_in_order,
                    "passed": page_count_passed,
                },
                "isometric_deviation": {
                    "within": iso_within_count,
                    "total": total_pages,
                    "ratio": iso_ratio,
                    "target_ratio": target_iso_ratio,
                    "passed": iso_passed,
                    "tolerance": float(
                        config["geometry"]["isometric_tolerance"]
                    ),
                    "crease_tolerance": float(
                        config["crease"]["truth_deviation_tolerance"]
                    ),
                    "definition": (
                        "normalised RMS truth-field deviation: logged "
                        "isometric_deviation for curved/creased pages, truth quad "
                        "deviation for flat pages; tolerance from config"
                    ),
                },
                "classification": {
                    "correct": class_correct,
                    "total": total_pages,
                    "accuracy": class_accuracy,
                    "target_accuracy": target_accuracy,
                    "passed": classification_passed,
                    "confusion": confusion,
                },
                "quality": {
                    "improved": quality_improved,
                    "total": total_pages,
                    "ratio": quality_ratio,
                    "target_ratio": target_quality_ratio,
                    "passed": quality_passed,
                    "min_delta": min(quality_deltas) if quality_deltas else None,
                },
                "log_completeness": {
                    "complete_pages": complete_pages,
                    "total": total_pages,
                    "ratio": completeness_ratio,
                    "passed": completeness_passed,
                    "required_fields": list(REQUIRED_LOG_FIELDS),
                    "error_counts": error_counts,
                },
            },
            "per_family": per_family,
            "pages": pages,
            "sample_check": SampleSpotCheck().build(
                self.sample_pdf, sample_target_pages
            ),
        }
        return report

    @staticmethod
    def _mean(values):
        values = [v for v in values if v is not None]
        if not values:
            return None
        return float(sum(values) / len(values))


class MarkdownReportRenderer:
    """Render the acceptance report as a human-readable Markdown summary."""

    def render(self, report) -> str:
        acceptance = report["acceptance"]
        criteria = acceptance["criteria"]
        labels = {
            "page_count_1to1": "Page count 1:1 and log lines == pages",
            "isometric_deviation_within_tolerance": "Isometric deviation within tolerance",
            "classification_accuracy": "Deformation classification accuracy",
            "quality_improved_every_page": "Quality score improves on every page",
            "log_schema_complete": "Log schema complete on every page",
        }
        params = report["parameters"]
        lines = [
            "# Cassiopeia acceptance report",
            "",
            "Generated for ticket T10 (issue #12) with the built-in default "
            "configuration (no `--config`).",
            "",
            "## Parameters",
            "",
            f"- Pages: {params['pages']}",
            f"- Seed: {params['seed']}",
            f"- Families: {', '.join(params['families'])}",
            f"- Content: {params['content']}",
            f"- Input PDF: `{report['artifacts']['input']}`",
            f"- Rectified PDF: `{report['artifacts']['output']}`",
            f"- Log: `{report['artifacts']['log']}`",
            f"- Truth: `{report['artifacts']['truth']}`",
            "",
            "## Summary",
            "",
            f"Overall result: **{'PASS' if acceptance['passed'] else 'FAIL'}**",
            "",
            "| criterion | result | target | passed |",
            "| --- | --- | --- | --- |",
        ]
        iso = acceptance["isometric_deviation"]
        cls = acceptance["classification"]
        qual = acceptance["quality"]
        comp = acceptance["log_completeness"]
        pc = acceptance["page_count"]
        rows = [
            (
                "page_count_1to1",
                f"in={pc['input']} out={pc['output']} log={pc['log_lines']} "
                f"ordered={self._fmt(pc['page_index_in_order'])}",
                "1:1",
            ),
            (
                "isometric_deviation_within_tolerance",
                f"{iso['within']}/{iso['total']} = {self._fmt_ratio(iso['ratio'])} "
                f"(tolerance {self._fmt(iso['tolerance'])})",
                f">= {self._fmt_ratio(iso['target_ratio'])}",
            ),
            (
                "classification_accuracy",
                f"{cls['correct']}/{cls['total']} = {self._fmt_ratio(cls['accuracy'])}",
                f">= {self._fmt_ratio(cls['target_accuracy'])}",
            ),
            (
                "quality_improved_every_page",
                f"{qual['improved']}/{qual['total']} = {self._fmt_ratio(qual['ratio'])} "
                f"(min delta {self._fmt(qual['min_delta'])})",
                "every page",
            ),
            (
                "log_schema_complete",
                f"{comp['complete_pages']}/{comp['total']} = "
                f"{self._fmt_ratio(comp['ratio'])}",
                "every page",
            ),
        ]
        for key, result, target in rows:
            lines.append(
                f"| {labels[key]} | {result} | {target} | "
                f"{'PASS' if criteria[key] else 'FAIL'} |"
            )

        lines += [
            "",
            "## Per-family breakdown",
            "",
            "| family | expected class | pages | class accuracy | isometric within "
            "| quality improved | log complete | mean iso deviation |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for family, stats in report["per_family"].items():
            lines.append(
                "| {family} | {cls} | {pages} | {ca} | {iw} | {qi} | {lc} | {dev} |".format(
                    family=family,
                    cls=stats["expected_class"],
                    pages=stats["pages"],
                    ca=self._fmt_ratio(stats["classification_accuracy"]),
                    iw=self._fmt_ratio(stats["isometric_within_ratio"]),
                    qi=self._fmt_ratio(stats["quality_improved_ratio"]),
                    lc=self._fmt_ratio(stats["log_complete_ratio"]),
                    dev=self._fmt(stats["mean_isometric_deviation"], digits=4),
                )
            )

        lines += [
            "",
            "## Per-page results",
            "",
            "| page | family | expected | predicted | dev | tol | ok | "
            "q before | q after | log ok | flags |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for page in report["pages"]:
            lines.append(
                "| {idx} | {fam} | {exp} | {pred} | {dev} | {tol} | {ok} | "
                "{qb} | {qa} | {log_ok} | {flags} |".format(
                    idx=page["page_index"],
                    fam=page["truth_family"],
                    exp=page["expected_class"],
                    pred=page["predicted_class"],
                    dev=self._fmt(page["isometric_deviation"], digits=4),
                    tol=self._fmt(page["isometric_tolerance"], digits=4),
                    ok=self._fmt(page["isometric_within_tolerance"]),
                    qb=self._fmt(page["quality_score_before"], digits=5),
                    qa=self._fmt(page["quality_score_after"], digits=5),
                    log_ok=self._fmt(page["log_complete"]),
                    flags=", ".join(page["flags"]) if page["flags"] else "-",
                )
            )

        if comp["error_counts"]:
            lines += ["", "### Log schema errors", ""]
            for message, count in comp["error_counts"].items():
                lines.append(f"- ({count}x) {message}")

        sample = report["sample_check"]
        lines += ["", "## Sample PDF manual spot check", ""]
        if not sample["provided"]:
            lines.append("- Status: TODO")
            lines.append(f"- {sample['todo']}")
            lines.append(
                f"- Target: manual visual spot-check of up to {sample['target_pages']} "
                "pages for visible degradation (stretched text, still-curved lines, "
                "cropped pages)."
            )
        else:
            lines.append(f"- Status: {sample['status']}")
            lines.append(
                f"- Sample PDF: `{sample['path']}` ({sample['page_count']} pages)"
            )
            lines.append(
                f"- Sampled pages ({len(sample['sampled_pages'])}): "
                + ", ".join(str(index) for index in sample["sampled_pages"])
            )
            lines.append(f"- {sample['todo']}")
            lines.append("")
            lines.append(
                "| page | text stretched | lines still curved | page cropped | notes |"
            )
            lines.append("| --- | --- | --- | --- | --- |")
            for item in sample["checklist"]:
                lines.append(
                    f"| {item['page_index']} | {self._fmt(item['text_stretched'])} | "
                    f"{self._fmt(item['lines_still_curved'])} | "
                    f"{self._fmt(item['page_cropped'])} | {self._fmt(item['notes'])} |"
                )

        lines += [
            "",
            "## Notes",
            "",
            "- Curved and creased pages log a truth-based normalised RMS "
            "`isometric_deviation`; flat pages do not log that field and are "
            "measured from the logged quad plus the truth deformation field "
            "(normalised by the output diagonal).",
            "- `quality_score_after > quality_score_before` is required on every "
            "page; deterministic numbers for a given seed.",
            "",
        ]
        return "\n".join(lines)

    @staticmethod
    def _fmt(value, digits=6):
        if value is None:
            return "n/a"
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return f"{value:.{digits}g}"
        return str(value)

    @staticmethod
    def _fmt_ratio(value):
        if value is None:
            return "n/a"
        return f"{100.0 * float(value):.1f}%"


class CliSubprocessRunner:
    """Run the cassiopeia CLI in a subprocess with the repository src on PYTHONPATH."""

    def run(self, args, timeout=600):
        env = os.environ.copy()
        src_dir = Path(__file__).resolve().parents[2] / "src"
        if src_dir.is_dir():
            existing = env.get("PYTHONPATH")
            env["PYTHONPATH"] = str(src_dir) + (
                os.pathsep + existing if existing else ""
            )
        completed = subprocess.run(
            [sys.executable, "-m", "cassiopeia", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"cassiopeia {' '.join(args)} failed ({completed.returncode}): "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        return completed


class AcceptanceRunner:
    """Generate synth + rectify artifacts with default config and write reports."""

    def __init__(self) -> None:
        self.cli = CliSubprocessRunner()

    def run(
        self,
        workdir,
        *,
        pages=18,
        seed=0,
        content="text",
        sample_pdf=None,
        json_out=None,
        markdown_out=None,
    ):
        if pages <= 0:
            raise ValueError("pages must be positive")
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        input_pdf = workdir / "synth.pdf"
        truth_path = workdir / "synth.truth.json"
        output_pdf = workdir / "rectified.pdf"
        log_path = workdir / "log.jsonl"

        self.cli.run(
            [
                "synth",
                "--family",
                "all",
                "--pages",
                str(pages),
                "--seed",
                str(seed),
                "--content",
                content,
                "-o",
                str(input_pdf),
                "--truth",
                str(truth_path),
            ]
        )
        # Acceptance always runs rectify with the default configuration (no --config).
        self.cli.run(
            [
                "rectify",
                str(input_pdf),
                "-o",
                str(output_pdf),
                "--log",
                str(log_path),
                "--truth",
                str(truth_path),
            ]
        )
        report = AcceptanceReportBuilder(
            input_pdf,
            output_pdf,
            log_path,
            truth_path,
            sample_pdf=sample_pdf,
            config=ConfigLoader.load(),
        ).build()
        json_path = (
            Path(json_out) if json_out else workdir / "acceptance_report.json"
        )
        markdown_path = (
            Path(markdown_out) if markdown_out else workdir / "acceptance_report.md"
        )
        json_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        markdown_path.write_text(
            MarkdownReportRenderer().render(report), encoding="utf-8"
        )
        return report, json_path, markdown_path


class AcceptanceCli:
    """Command-line interface for the acceptance report generator."""

    def add_subparser(self, subparsers):
        parser = subparsers.add_parser(
            "acceptance",
            help="Run the six-family synthetic acceptance set and write a report",
        )
        self._add_arguments(parser)
        return parser

    def build_parser(self):
        parser = argparse.ArgumentParser(
            prog="python -m cassiopeia.acceptance",
            description="Generate a six-family Cassiopeia v1 acceptance report",
        )
        self._add_arguments(parser)
        return parser

    def _add_arguments(self, parser):
        parser.add_argument(
            "--workdir",
            required=True,
            help="Directory for synth/rectify artifacts and reports",
        )
        parser.add_argument("--pages", type=int, default=18, help="Synthetic pages")
        parser.add_argument("--seed", type=int, default=0, help="Synthetic seed")
        parser.add_argument(
            "--content", default="text", help="Synthetic page content"
        )
        parser.add_argument(
            "--sample",
            default=None,
            help="Optional sample PDF for the 20-page manual spot-check record",
        )
        parser.add_argument(
            "--report-json",
            default=None,
            help="Report JSON path (default WORKDIR/acceptance_report.json)",
        )
        parser.add_argument(
            "--report-markdown",
            default=None,
            help="Report Markdown path (default WORKDIR/acceptance_report.md)",
        )

    def run_command(self, args) -> int:
        try:
            report, json_path, markdown_path = AcceptanceRunner().run(
                args.workdir,
                pages=args.pages,
                seed=args.seed,
                content=args.content,
                sample_pdf=args.sample,
                json_out=args.report_json,
                markdown_out=args.report_markdown,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"cassiopeia acceptance: {exc}", file=sys.stderr)
            return 2
        acceptance = report["acceptance"]
        status = "PASS" if acceptance["passed"] else "FAIL"
        print(
            f"acceptance {status}: pages={acceptance['page_count']['input']} "
            f"iso={acceptance['isometric_deviation']['within']}/"
            f"{acceptance['isometric_deviation']['total']} "
            f"class_accuracy={acceptance['classification']['accuracy']:.3f} "
            f"quality={acceptance['quality']['improved']}/"
            f"{acceptance['quality']['total']} "
            f"log_complete={acceptance['log_completeness']['complete_pages']}/"
            f"{acceptance['log_completeness']['total']}"
        )
        print(f"report: {json_path}")
        print(f"markdown: {markdown_path}")
        return 0 if acceptance["passed"] else 1


def main(argv=None) -> int:
    parser = AcceptanceCli().build_parser()
    args = parser.parse_args(argv)
    return AcceptanceCli().run_command(args)


if __name__ == "__main__":
    sys.exit(main())
