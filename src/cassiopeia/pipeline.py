"""Per-page rectification pipeline orchestration."""

from __future__ import annotations

import time

import pymupdf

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
    }


def process_page(in_doc, out_doc, page_index, config, page_size=None) -> dict:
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
    write_image_page(out_doc, raster.rgb, width_pt, height_pt)
    record["output_page_size_pt"] = [width_pt, height_pt]
    return record


def rectify_pdf(input_path, output_path, log_path, config, page_size=None) -> list[dict]:
    in_doc = pymupdf.open(str(input_path))
    out_doc = pymupdf.open()
    records = []
    try:
        for page_index in range(len(in_doc)):
            started = time.perf_counter()
            record = process_page(in_doc, out_doc, page_index, config, page_size)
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
