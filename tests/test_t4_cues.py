"""Behaviour tests for T4 shape cues, quality scoring and cue backend slot."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cassiopeia.cli import main as cli_main
from cassiopeia.config import DEFAULT_CONFIG, ConfigLoader
from cassiopeia.cues import ClassicalBackend, CueBackend, CueBackendRegistry
from cassiopeia.synth import FlatPageRenderer, SynthGenerator, SynthPageGenerator
from pdf_helpers import read_log

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
FAMILIES = [
    "similarity",
    "homography",
    "cylinder",
    "cone",
    "general_developable",
    "crease",
]
CUE_TOP_LEVEL_KEYS = (
    "shape_cues_used",
    "cue_sufficiency",
    "cues",
    "text_line_residual_before",
    "text_line_residual_after",
    "vertical_stroke_straightness",
    "quality_score",
    "quality_score_before",
    "quality_score_after",
    "features",
    "stages",
)
FEATURE_KEYS = (
    "boundary_quad_residual",
    "boundary_rectangularity",
    "text_line_curvature_mean",
    "text_line_curvature_sign_consistency",
    "vertical_stroke_straightness",
    "cue_sufficiency",
)


SPY_CALLS: list[int] = []


class SpyBackend(CueBackend):
    """Cue backend delegating to the classical backend and recording calls."""

    name = "spy"

    def __init__(self):
        self._classical = ClassicalBackend()

    def extract(self, image_bgr, cfg=None):
        SPY_CALLS.append(1)
        result = self._classical.extract(image_bgr, cfg)
        result.backend = self.name
        return result


def _synth(run_cli, tmp_path, family, pages=5, seed=3, content="text", name="synth"):
    pdf = tmp_path / f"{name}.pdf"
    truth = tmp_path / f"{name}.truth.json"
    result = run_cli(
        "synth",
        "--family",
        family,
        "--pages",
        str(pages),
        "--seed",
        str(seed),
        "--content",
        content,
        "-o",
        pdf,
        "--truth",
        truth,
    )
    assert result.returncode == 0, result.stderr
    return pdf


def _rectify(run_cli, tmp_path, in_pdf, name="rectified", config=None):
    out_pdf = tmp_path / f"{name}.pdf"
    log = tmp_path / f"{name}.jsonl"
    args = ["rectify", in_pdf, "-o", out_pdf, "--log", log]
    if config is not None:
        args += ["--config", config]
    result = run_cli(*args)
    assert result.returncode == 0, result.stderr
    return out_pdf, read_log(log)


def _assert_numeric(value):
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    assert np.isfinite(value)


@pytest.mark.parametrize("family", FAMILIES)
def test_all_families_log_cue_fields_and_quality(tmp_path, run_cli, family):
    pdf = _synth(run_cli, tmp_path, family, pages=5, seed=3)
    _, records = _rectify(run_cli, tmp_path, pdf)
    assert len(records) == 5
    for rec in records:
        for key in CUE_TOP_LEVEL_KEYS:
            assert key in rec, f"missing log key {key}"
        assert isinstance(rec["shape_cues_used"], list)
        assert "text_lines" in rec["shape_cues_used"]
        assert "page_boundary" in rec["shape_cues_used"]
        assert rec["cue_sufficiency"] is True
        assert isinstance(rec["cues"], dict)
        assert rec["cues"]["backend"] == "classical"
        assert rec["cues"]["text_line_count"] >= 5
        assert 0.0 < rec["cues"]["coverage"] <= 1.0
        _assert_numeric(rec["text_line_residual_before"])
        _assert_numeric(rec["text_line_residual_after"])
        assert rec["text_line_residual_before"] >= 0.0
        _assert_numeric(rec["vertical_stroke_straightness"])
        assert 0.0 <= rec["vertical_stroke_straightness"] <= 1.0
        for key in ("quality_score", "quality_score_before", "quality_score_after"):
            _assert_numeric(rec[key])
            assert 0.0 <= rec[key] <= 1.0
        assert rec["quality_score"] == rec["quality_score_after"]
        assert isinstance(rec["features"], dict)
        for key in FEATURE_KEYS:
            assert key in rec["features"], f"missing feature {key}"
        assert rec["features"]["cue_sufficiency"] is True
        _assert_numeric(rec["features"]["boundary_quad_residual"])
        _assert_numeric(rec["features"]["boundary_rectangularity"])
        _assert_numeric(rec["features"]["text_line_curvature_mean"])
        _assert_numeric(rec["features"]["text_line_curvature_sign_consistency"])
        assert 0.0 <= rec["features"]["boundary_rectangularity"] <= 1.0
        assert isinstance(rec["stages"], dict)
        assert "cues_before" in rec["stages"]
        assert "cues_after" in rec["stages"]
        for stage in ("cues_before", "cues_after"):
            assert rec["stages"][stage]["backend"] == "classical"
            assert "quality_score" in rec["stages"][stage]


def test_blank_page_has_no_text_cues(tmp_path, run_cli):
    pdf = _synth(run_cli, tmp_path, "cylinder", pages=3, seed=4, content="blank")
    _, records = _rectify(run_cli, tmp_path, pdf)
    assert len(records) == 3
    for rec in records:
        assert rec["cue_sufficiency"] is False
        assert rec["cues"]["text_line_count"] == 0
        assert rec["features"]["text_line_count"] == 0
        assert "text_lines" not in rec["shape_cues_used"]
        _assert_numeric(rec["quality_score"])
        assert 0.0 <= rec["quality_score"] <= 1.0


def test_cylinder_text_lines_curved_with_consistent_sign(tmp_path, run_cli):
    pdf = _synth(run_cli, tmp_path, "cylinder", pages=5, seed=3, name="cyl")
    _, records = _rectify(run_cli, tmp_path, pdf, name="cyl")
    for rec in records:
        curv = rec["features"]["text_line_curvature_mean"]
        assert abs(curv) > 0.03, rec
        cons = rec["features"]["text_line_curvature_sign_consistency"]
        assert cons >= 0.8, rec
        assert rec["cues"]["text_line_count"] >= 5


@pytest.mark.parametrize("family", ["similarity", "homography"])
def test_flat_and_similarity_text_lines_are_straight(tmp_path, run_cli, family):
    pdf = _synth(run_cli, tmp_path, family, pages=5, seed=3, name=family)
    _, records = _rectify(run_cli, tmp_path, pdf, name=family)
    for rec in records:
        curv = rec["features"]["text_line_curvature_mean"]
        assert abs(curv) < 0.02, rec
        assert rec["text_line_residual_before"] < 0.003, rec
        assert rec["features"]["boundary_rectangularity"] > 0.9, rec


def test_config_can_switch_cues_backend_and_unknown_backend_errors(tmp_path, run_cli):
    pdf = _synth(run_cli, tmp_path, "similarity", pages=1, seed=5, name="sw")
    config = tmp_path / "alt.toml"
    config.write_text(
        '[cues]\nbackend = "definitely-not-a-backend"\n', encoding="utf-8"
    )
    out_pdf = tmp_path / "out.pdf"
    log = tmp_path / "log.jsonl"
    result = run_cli("rectify", pdf, "-o", out_pdf, "--log", log, "--config", config)
    assert result.returncode != 0
    assert "backend" in result.stderr.lower()
    assert "Traceback" not in result.stderr


def test_default_backend_imports_no_deep_learning_modules():
    forbidden = (
        "torch",
        "tensorflow",
        "keras",
        "jax",
        "onnx",
        "onnxruntime",
        "paddle",
        "transformers",
        "ultralytics",
        "detectron2",
    )
    script = f"""
import json, sys
import numpy as np
from cassiopeia.config import ConfigLoader
from cassiopeia.cues import CueBackendRegistry
from cassiopeia.synth import SynthPageGenerator
spec = SynthPageGenerator().generate("similarity", 1, seed=1)[0]
backend = CueBackendRegistry.get("classical", ConfigLoader.load())
res = backend.extract(np.ascontiguousarray(spec.image_rgb[:, :, ::-1]), ConfigLoader.load())
loaded = sorted(m for m in sys.modules if m.split('.')[0] in {forbidden!r})
print(json.dumps({{"forbidden": loaded, "lines": res.text_line_count}}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["forbidden"] == []
    assert payload["lines"] >= 5


def test_registered_backend_can_be_selected_by_config(tmp_path):
    SPY_CALLS.clear()
    CueBackendRegistry.register("spy", SpyBackend)
    assert "spy" in CueBackendRegistry.available()
    cfg = ConfigLoader.load()
    cfg["cues"]["backend"] = "spy"
    assert CueBackendRegistry.get(cfg=cfg).name == "spy"

    pdf = tmp_path / "spy.pdf"
    truth = tmp_path / "spy.truth.json"
    SynthGenerator().generate("similarity", 1, 7, pdf, truth)
    config = tmp_path / "spy.toml"
    config.write_text('[cues]\nbackend = "spy"\n', encoding="utf-8")
    out_pdf = tmp_path / "spy_out.pdf"
    log = tmp_path / "spy.jsonl"
    rc = cli_main(
        ["rectify", str(pdf), "-o", str(out_pdf), "--log", str(log),
         "--config", str(config)]
    )
    assert rc == 0
    assert out_pdf.exists()
    record = read_log(log)[0]
    assert record["cues"]["backend"] == "spy"
    assert record["cues"]["after"]["backend"] == "spy"
    assert record["stages"]["cues_before"]["backend"] == "spy"
    assert record["stages"]["cues_after"]["backend"] == "spy"
    # Called once for the input cues and once for the output cues.
    assert len(SPY_CALLS) >= 2


def test_default_toml_mirrors_default_config():
    loaded = ConfigLoader.load(REPO_ROOT / "config" / "default.toml")
    assert loaded == DEFAULT_CONFIG
    assert loaded["cues"]["backend"] == "classical"


def test_cues_package_source_has_no_deep_learning_imports():
    forbidden = {
        "torch", "tensorflow", "keras", "jax", "onnx", "onnxruntime",
        "paddle", "transformers", "ultralytics", "detectron2", "timm",
        "open_clip", "mmdet", "mmocr",
    }
    for path in (SRC_DIR / "cassiopeia" / "cues").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden), f"{path.name} imports {imported & forbidden}"


def test_full_frame_rectified_page_has_rectangular_boundary():
    rgb = FlatPageRenderer().render("text", 240, 320, seed=2)
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    result = CueBackendRegistry.get("classical", ConfigLoader.load()).extract(
        bgr, ConfigLoader.load()
    )
    assert result.boundary_found is True
    assert result.boundary_quad_residual == 0.0
    assert result.boundary_rectangularity == 1.0
    assert result.text_line_count >= 5
    assert result.cue_sufficiency is True
    assert "page_boundary" in result.shape_cues_used()
