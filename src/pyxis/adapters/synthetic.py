"""Outer synthetic-data adapter: deterministic textbook pages with degradations.

This module composes Cassiopeia's flat textbook page renderer, a Chinese
textbook page renderer and six geometric deformation families with an ordered
chain of photometric degradations. Every sample carries the exact parameters
and truth used to generate it. Synthetic samples are explicitly marked as
synthetic and enter Pyxis through the same data manifest as real scans; they
never enter the frozen real test set.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from cassiopeia.synth import deform, page
from pyxis.adapters.datasets import GitOutputGuard
from pyxis.adapters.storage import AtomicFileWriter, FileChecksum, ImageFileWriter

CONTENTS = page.CONTENTS
CHINESE_CONTENT = "chinese_text"
ALL_CONTENTS = (*CONTENTS, CHINESE_CONTENT)
GEOMETRY_FAMILIES = deform.FAMILIES
PHOTOMETRIC_KINDS = (
    "shadow",
    "uneven_illumination",
    "show_through",
    "noise",
    "jpeg",
    "moire",
)
SCENARIOS = ("normal", "low_cue", "misuse", "extreme")
DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 640


@dataclass(frozen=True)
class PhotometricDegradation:
    """One photometric degradation in the ordered composition chain."""

    kind: str
    params: dict


@dataclass(frozen=True)
class SyntheticPage:
    """One generated synthetic page: clean source, degraded image and truth."""

    page_index: int
    content: str
    geometry_family: str
    geometry_params: dict
    source_rgb: np.ndarray = field(repr=False)
    image_rgb: np.ndarray = field(repr=False)
    photometric_ops: tuple = ()
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    seed: int = 0
    truth: dict = field(default_factory=dict)
    scenario: str = "normal"

    def to_truth_dict(self) -> dict:
        return dict(self.truth)


class PageSeed:
    """Derive deterministic per-page seeds from a run seed and stream id."""

    @staticmethod
    def derive(seed: int, page_index: int, stream: int) -> int:
        seq = np.random.SeedSequence(
            [int(seed) & 0xFFFFFFFF, int(page_index), int(stream)]
        )
        return int(seq.generate_state(1, dtype=np.uint32)[0])


class ContentResolver:
    """Resolve a content request into a per-page list of content kinds."""

    def resolve(self, content: str, count: int) -> list[str]:
        if content == "mixed":
            return [CONTENTS[i % len(CONTENTS)] for i in range(count)]
        if content == "mixed_all":
            return [ALL_CONTENTS[i % len(ALL_CONTENTS)] for i in range(count)]
        if content in ALL_CONTENTS:
            return [content] * count
        raise ValueError(
            f"unknown content kind {content!r}; expected one of "
            f"{', '.join(ALL_CONTENTS)}, 'mixed', or 'mixed_all'"
        )


class GeometryResolver:
    """Resolve a geometry request into a per-page list of deformation families."""

    def resolve(self, geometry: str, count: int) -> list[str]:
        if geometry in ("none", None):
            return ["none"] * count
        if geometry == "all":
            tokens = list(GEOMETRY_FAMILIES)
        elif geometry in GEOMETRY_FAMILIES:
            tokens = [geometry]
        else:
            raise ValueError(
                f"unknown geometry family {geometry!r}; expected one of "
                f"{', '.join(GEOMETRY_FAMILIES)}, 'none', or 'all'"
            )
        if len(tokens) == 1:
            return tokens * count
        return [tokens[i % len(tokens)] for i in range(count)]


class PhotometricSpecResolver:
    """Normalize a photometric spec to an ordered list of {kind, params|None}."""

    def resolve(self, photometric) -> list[dict]:
        if photometric in (None, "none"):
            return []
        if isinstance(photometric, str):
            if photometric == "all":
                return [{"kind": kind, "params": None} for kind in PHOTOMETRIC_KINDS]
            tokens = [token.strip() for token in photometric.split(",") if token.strip()]
            specs = [{"kind": token, "params": None} for token in tokens]
        else:
            specs = []
            for item in photometric:
                if isinstance(item, str):
                    specs.append({"kind": item, "params": None})
                elif isinstance(item, dict):
                    specs.append(
                        {"kind": item.get("kind"), "params": item.get("params")}
                    )
                else:
                    raise ValueError(f"invalid photometric op spec {item!r}")
        for spec in specs:
            if spec["kind"] not in PHOTOMETRIC_KINDS:
                raise ValueError(
                    f"unknown photometric degradation {spec['kind']!r}; expected one of "
                    f"{', '.join(PHOTOMETRIC_KINDS)}, 'none', or 'all'"
                )
        return specs


class PhotometricParamSampler:
    """Sample exact parameters for one photometric degradation kind."""

    def sample(self, kind: str, rng, width: int, height: int) -> dict:
        if kind == "shadow":
            return {
                "strength": float(rng.uniform(0.18, 0.42)),
                "center_x_ratio": float(rng.uniform(0.05, 0.95)),
                "sigma_ratio": float(rng.uniform(0.08, 0.22)),
            }
        if kind == "uneven_illumination":
            return {
                "gradient_x": float(rng.uniform(-0.18, 0.18)),
                "gradient_y": float(rng.uniform(-0.12, 0.12)),
                "vignette": float(rng.uniform(0.05, 0.25)),
                "amplitude": float(rng.uniform(0.0, 0.08)),
                "wavelength_ratio": float(rng.uniform(0.8, 1.6)),
                "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            }
        if kind == "show_through":
            return {
                "strength": float(rng.uniform(0.08, 0.22)),
                "blur_sigma": float(rng.uniform(1.0, 2.5)),
                "background_sigma": float(rng.uniform(6.0, 12.0)),
            }
        if kind == "noise":
            return {
                "sigma": float(rng.uniform(4.0, 16.0)),
                "seed": int(rng.integers(0, 2**31 - 1)),
            }
        if kind == "jpeg":
            return {"quality": int(rng.integers(25, 76))}
        if kind == "moire":
            return {
                "amplitude": float(rng.uniform(0.05, 0.16)),
                "frequency_x": float(rng.uniform(12.0, 40.0)),
                "frequency_y": float(rng.uniform(-6.0, 6.0)),
                "angle_deg": float(rng.uniform(-25.0, 25.0)),
                "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            }
        raise ValueError(f"unknown photometric degradation {kind!r}")


class PhotometricDegradationApplier:
    """Apply photometric degradations deterministically from exact params."""

    def __init__(self):
        self._appliers = {
            "shadow": self.shadow,
            "uneven_illumination": self.uneven_illumination,
            "show_through": self.show_through,
            "noise": self.noise,
            "jpeg": self.jpeg,
            "moire": self.moire,
        }

    @staticmethod
    def normalized_grid(width: int, height: int):
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
        xn = xx / max(width - 1, 1)
        yn = yy / max(height - 1, 1)
        return xn, yn

    def shadow(self, image: np.ndarray, params: dict) -> np.ndarray:
        height, width = image.shape[:2]
        xn, _ = self.normalized_grid(width, height)
        cx = float(params["center_x_ratio"])
        sigma = max(float(params["sigma_ratio"]), 1e-6)
        strength = float(params["strength"])
        factor = 1.0 - strength * np.exp(-((xn - cx) ** 2) / (2.0 * sigma * sigma))
        out = image.astype(np.float64) * factor[:, :, None]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def uneven_illumination(self, image: np.ndarray, params: dict) -> np.ndarray:
        height, width = image.shape[:2]
        xn, yn = self.normalized_grid(width, height)
        factor = (
            1.0
            + float(params["gradient_x"]) * (xn - 0.5)
            + float(params["gradient_y"]) * (yn - 0.5)
            - float(params["vignette"]) * ((xn - 0.5) ** 2 + (yn - 0.5) ** 2)
            + float(params["amplitude"])
            * np.sin(
                2.0 * math.pi * xn / max(float(params["wavelength_ratio"]), 1e-6)
                + float(params["phase"])
            )
        )
        factor = np.clip(factor, 0.15, 1.6)
        out = image.astype(np.float64) * factor[:, :, None]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def show_through(self, image: np.ndarray, params: dict) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
        background = cv2.GaussianBlur(
            gray, (0, 0), max(float(params["background_sigma"]), 0.1)
        )
        ink = np.clip(background - gray, 0.0, 255.0)
        ink = cv2.GaussianBlur(ink, (0, 0), max(float(params["blur_sigma"]), 0.1))
        ink = cv2.flip(ink, 1)
        factor = 1.0 - float(params["strength"]) * (ink / 255.0)
        out = image.astype(np.float64) * factor[:, :, None]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def noise(self, image: np.ndarray, params: dict) -> np.ndarray:
        rng = np.random.default_rng(int(params["seed"]))
        noise = rng.normal(0.0, float(params["sigma"]), size=image.shape)
        out = image.astype(np.float64) + noise
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def jpeg(self, image: np.ndarray, params: dict) -> np.ndarray:
        quality = int(params["quality"])
        ok, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        if not ok:
            raise ValueError("JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return np.ascontiguousarray(decoded, dtype=np.uint8)

    def moire(self, image: np.ndarray, params: dict) -> np.ndarray:
        height, width = image.shape[:2]
        xn, yn = self.normalized_grid(width, height)
        theta = math.radians(float(params["angle_deg"]))
        xr = xn * math.cos(theta) + yn * math.sin(theta)
        yr = -xn * math.sin(theta) + yn * math.cos(theta)
        pattern = np.sin(
            2.0
            * math.pi
            * (float(params["frequency_x"]) * xr + float(params["frequency_y"]) * yr)
            + float(params["phase"])
        )
        factor = 1.0 + float(params["amplitude"]) * pattern
        out = image.astype(np.float64) * factor[:, :, None]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def apply(self, image: np.ndarray, kind: str, params: dict) -> np.ndarray:
        applier = self._appliers.get(kind)
        if applier is None:
            raise ValueError(f"unknown photometric degradation {kind!r}")
        return applier(np.asarray(image, dtype=np.uint8), params)


class ChineseTextbookPageRenderer:
    """Render a deterministic Chinese-textbook-style page without font assets.

    Chinese characters are simulated as square glyph cells filled with
    deterministic strokes, laid out as a title and body paragraphs with an
    optional continuous-tone figure block.
    """

    def _draw_glyph(self, canvas, x, y, size, rng, ink, bold=False):
        thickness = 2 if bold else 1
        strokes = int(rng.integers(2, 5))
        for _ in range(strokes):
            kind = int(rng.integers(0, 3))
            if kind == 0:
                yy = y + int(rng.integers(1, max(size - 1, 2)))
                cv2.line(canvas, (x + 1, yy), (x + size - 2, yy), ink, thickness)
            elif kind == 1:
                xx = x + int(rng.integers(1, max(size - 1, 2)))
                cv2.line(canvas, (xx, y + 1), (xx, y + size - 2), ink, thickness)
            else:
                cv2.line(
                    canvas, (x + 1, y + size - 2), (x + size - 2, y + 1), ink, thickness
                )

    def render(self, width: int, height: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        paper = np.array([246.0, 244.0, 236.0], dtype=np.float32)
        img = np.broadcast_to(paper, (height, width, 3)).astype(np.float32).copy()
        img += rng.normal(0.0, 2.0, (height, width, 1))
        canvas = np.clip(np.round(img), 0, 255).astype(np.uint8)
        ink = (28, 26, 24)
        margin = max(6, min(width, height) // 14)
        cell = max(5, min(width, height) // 24)
        gap = max(1, cell // 5)
        y = margin
        x = margin
        title_cells = max(3, (width - 2 * margin) // (cell + gap) // 2)
        for _ in range(title_cells):
            self._draw_glyph(canvas, x, y, cell, rng, ink, bold=True)
            x += cell + gap
        y += cell + gap * 3
        line_height = cell + gap * 2
        max_x = width - margin - cell
        while y + cell < height - margin:
            x = margin
            if rng.random() < 0.2:
                x += cell + gap
            while x <= max_x:
                if rng.random() < 0.04:
                    x += cell + gap
                    continue
                self._draw_glyph(canvas, x, y, cell, rng, ink)
                x += cell + gap
            y += line_height
            if rng.random() < 0.12:
                y += line_height
        if rng.random() < 0.35 and height > 120:
            fh = max(16, height // 5)
            fw = max(16, width // 3)
            fy = height // 2 - fh // 2
            fx = width - margin - fw
            yy, xx = np.mgrid[0:fh, 0:fw]
            value = (
                90.0
                + 60.0 * np.sin(xx / max(fw, 1) * 3.0)
                + 40.0 * (yy / max(fh, 1))
            ).clip(20, 220).astype(np.uint8)
            block = np.stack(
                [value, (value * 0.95).astype(np.uint8), (value * 0.85).astype(np.uint8)],
                axis=2,
            )
            canvas[fy : fy + fh, fx : fx + fw] = block
        return canvas


class ScenarioPresets:
    """Post-processors for low-cue, misuse and extreme synthetic scenarios."""

    def low_cue(self, image: np.ndarray, source: np.ndarray) -> np.ndarray:
        out = image.copy()
        background = np.array([32, 32, 32], dtype=np.int16)
        near_bg = np.max(np.abs(out.astype(np.int16) - background), axis=2) <= 24
        out[near_bg] = 255
        faded = 255.0 - (255.0 - out.astype(np.float32)) * 0.45
        return np.clip(np.round(faded), 0, 255).astype(np.uint8)

    def misuse(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
        height, width = image.shape[:2]
        xs = np.arange(width, dtype=float) + 0.5
        xc = 0.5 * width
        sigma = max(3.0, width / 100.0)
        strength = 0.35
        factor = 1.0 - strength * np.exp(-((xs - xc) ** 2) / (2.0 * sigma * sigma))
        out = np.clip(
            image.astype(np.float32) * factor[None, :, None], 0, 255
        ).astype(np.uint8)
        return out, {
            "kind": "ridge_only_shading",
            "center_x": float(xc),
            "sigma_px": float(sigma),
            "strength": strength,
        }

    def extreme(self, image: np.ndarray, rng) -> tuple[np.ndarray, dict]:
        height, width = image.shape[:2]
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        xn = xx / max(width - 1, 1)
        yn = yy / max(height - 1, 1)
        field = 0.3 + 0.7 * (0.5 * xn + 0.5 * (1.0 - yn))
        faded = 255.0 - (255.0 - image.astype(np.float32)) * 0.35
        out = faded * field[..., None]
        noise_sigma = 14.0
        out = out + rng.normal(0.0, noise_sigma, out.shape)
        params = {
            "fade": 0.35,
            "illumination_lo": 0.3,
            "noise_sigma": noise_sigma,
        }
        return np.clip(np.round(out), 0, 255).astype(np.uint8), params


class SyntheticPageGenerator:
    """Generate deterministic synthetic pages (clean source + degraded image)."""

    def __init__(self):
        self.content_resolver = ContentResolver()
        self.geometry_resolver = GeometryResolver()
        self.photometric_resolver = PhotometricSpecResolver()
        self.param_sampler = PhotometricParamSampler()
        self.applier = PhotometricDegradationApplier()
        self.chinese_renderer = ChineseTextbookPageRenderer()
        self.scenarios = ScenarioPresets()
        self.page_renderer = page.FlatPageRenderer()
        self.deformation_sampler = deform.DeformationSampler()

    def _render_source(self, kind: str, width: int, height: int, seed: int):
        if kind == CHINESE_CONTENT:
            return self.chinese_renderer.render(width, height, seed)
        return self.page_renderer.render(kind, width, height, seed=seed)

    def _extreme_geometry_params(self, family: str, params: dict) -> dict:
        adjusted = dict(params)
        if family == "cylinder":
            adjusted["radius_ratio"] = 0.42
            adjusted["depth_ratio"] = 1.25
        elif family == "crease":
            adjusted["jump_deg"] = 25.0
            adjusted["curvature_radius_ratio"] = 0.6
        return adjusted

    def generate(
        self,
        *,
        count: int = 1,
        seed: int = 0,
        content: str = "text",
        geometry: str = "none",
        photometric="none",
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        scenario: str = "normal",
    ) -> list[SyntheticPage]:
        count = int(count)
        width = int(width)
        height = int(height)
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        if width < 64 or height < 64:
            raise ValueError(f"canvas size {width}x{height} is too small (need >= 64 px)")
        if scenario not in SCENARIOS:
            raise ValueError(
                f"unknown scenario {scenario!r}; expected one of {', '.join(SCENARIOS)}"
            )
        contents = self.content_resolver.resolve(content, count)
        families = self.geometry_resolver.resolve(geometry, count)
        op_specs = self.photometric_resolver.resolve(photometric)

        pages: list[SyntheticPage] = []
        for index, (kind, family) in enumerate(zip(contents, families)):
            source = self._render_source(
                kind, width, height, PageSeed.derive(seed, index, 1)
            )
            image = source.copy()
            geometry_params = {}
            field = None
            degradation_order: list[str] = []
            if family != "none":
                rng = np.random.default_rng(
                    np.random.SeedSequence([int(seed) & 0xFFFFFFFF, index])
                )
                geometry_params = self.deformation_sampler.sample(family, rng, width, height)
                if scenario == "extreme":
                    geometry_params = self._extreme_geometry_params(
                        family, geometry_params
                    )
                    if family in {"cylinder", "crease"}:
                        if family == "cylinder":
                            cross_section = deform.CylinderCrossSection(
                                float(geometry_params["radius_ratio"]) * width
                            )
                        else:
                            cross_section = deform.CreaseCrossSection(
                                geometry_params, width
                            )
                        geometry_params = deform.ProjectionFitter.fit(
                            geometry_params,
                            width,
                            height,
                            cross_section,
                            focal=float(geometry_params["depth_ratio"]) * width,
                        )
                        geometry_params["projection_refit"] = "extreme_cross_section"
                deformation = deform.Deformation(family, geometry_params, width, height)
                image = deformation.render(source)
                field = deformation.field(deform.FIELD_STEP)
                degradation_order.append(f"geometry:{family}")

            photo_rng = np.random.default_rng(
                np.random.SeedSequence([int(seed) & 0xFFFFFFFF, index, 2])
            )
            photometric_ops: list[PhotometricDegradation] = []
            photometric_truth: list[dict] = []
            for spec in op_specs:
                op_kind = spec["kind"]
                if spec["params"] is None:
                    params = self.param_sampler.sample(
                        op_kind, photo_rng, width, height
                    )
                else:
                    params = dict(spec["params"])
                image = self.applier.apply(image, op_kind, params)
                photometric_ops.append(PhotometricDegradation(kind=op_kind, params=params))
                photometric_truth.append({"kind": op_kind, "params": params})
                degradation_order.append(op_kind)

            scenario_truth: dict = {"name": scenario}
            if scenario == "low_cue":
                image = self.scenarios.low_cue(image, source)
                scenario_truth["postprocess"] = "remove_dark_border_and_fade_ink"
                degradation_order.append("scenario:low_cue")
            elif scenario == "misuse":
                image, misuse_params = self.scenarios.misuse(image)
                scenario_truth["misuse"] = misuse_params
                degradation_order.append("scenario:misuse")
            elif scenario == "extreme":
                image, extreme_params = self.scenarios.extreme(image, photo_rng)
                scenario_truth["extreme"] = extreme_params
                degradation_order.append("scenario:extreme")

            truth = {
                "page_index": index,
                "synthetic": True,
                "content": kind,
                "scenario": scenario_truth,
                "geometry": {
                    "family": family,
                    "params": geometry_params,
                    "field": field,
                },
                "photometric": photometric_truth,
                "degradation_order": degradation_order,
                "width": width,
                "height": height,
                "seed": int(seed),
            }
            pages.append(
                SyntheticPage(
                    page_index=index,
                    content=kind,
                    geometry_family=family,
                    geometry_params=geometry_params,
                    photometric_ops=tuple(photometric_ops),
                    width=width,
                    height=height,
                    seed=int(seed),
                    source_rgb=source,
                    image_rgb=image,
                    truth=truth,
                    scenario=scenario,
                )
            )
        return pages


class SyntheticTruthReader:
    """Read a synthetic truth JSON file."""

    def read(self, path) -> dict:
        return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class SyntheticDataset:
    """A written synthetic dataset: manifest, truth directory and pages."""

    manifest_path: Path
    truth_dir: Path
    pages: tuple


class SyntheticDatasetWriter:
    """Generate synthetic pages and write a unified Pyxis data manifest.

    The output directory holds degraded page images (``images/``), clean flat
    reference pages (``references/``), per-page exact truth (``truth/``) and a
    ``manifest.json`` accepted by ``pyxis prepare``. Synthetic entries are
    marked ``synthetic: true`` and grouped under ``synthetic/...`` so they can
    never be confused with real scans or enter the frozen real test set.
    """

    def __init__(self):
        self.generator = SyntheticPageGenerator()
        self.writer = AtomicFileWriter()
        self.images = ImageFileWriter()
        self.output_guard = GitOutputGuard()

    def write(
        self,
        out_dir,
        *,
        count: int = 1,
        seed: int = 0,
        content: str = "text",
        geometry: str = "none",
        photometric="none",
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        split: str = "train",
        group_prefix: str = "synthetic",
        scenario: str = "normal",
    ) -> SyntheticDataset:
        if split not in {"train", "val"}:
            raise ValueError("synthetic --split must be train or val, never test")
        out = Path(out_dir)
        self.output_guard.ensure_outside_git(out)
        pages = self.generator.generate(
            count=count,
            seed=seed,
            content=content,
            geometry=geometry,
            photometric=photometric,
            width=width,
            height=height,
            scenario=scenario,
        )
        entries: list[dict] = []
        for page_spec in pages:
            scenario_suffix = (
                "" if page_spec.scenario == "normal" else f"-{page_spec.scenario}"
            )
            entry_id = (
                f"synthetic-{int(seed)}-{page_spec.page_index:04d}-"
                f"{page_spec.content}-{page_spec.geometry_family}{scenario_suffix}"
            )
            image_rel = Path("images") / f"{entry_id}.png"
            reference_rel = Path("references") / f"{entry_id}.png"
            truth_rel = Path("truth") / f"{entry_id}.json"
            self.images.write_png(out / image_rel, page_spec.image_rgb)
            self.images.write_png(out / reference_rel, page_spec.source_rgb)
            image_checksum = FileChecksum.sha256(out / image_rel)
            reference_checksum = FileChecksum.sha256(out / reference_rel)
            truth = dict(page_spec.truth)
            truth.update(
                {
                    "id": entry_id,
                    "image_checksum": image_checksum,
                    "source_checksum": reference_checksum,
                }
            )
            self.writer.write_json(out / truth_rel, truth)
            entries.append(
                {
                    "id": entry_id,
                    "kind": "paired",
                    "source": "pyxis synthetic generator (synthetic, not real scan)",
                    "download_channel": "local generation",
                    "license": "CC0-1.0",
                    "terms": "https://creativecommons.org/publicdomain/zero/1.0/",
                    "license_status": "verified",
                    "checksum": image_checksum,
                    "group": (
                        f"{group_prefix}/{page_spec.content}/{page_spec.seed}/"
                        f"{page_spec.page_index}"
                    ),
                    "path": image_rel.as_posix(),
                    "reference_path": reference_rel.as_posix(),
                    "reference_checksum": reference_checksum,
                    "usage": "train",
                    "split": split,
                    "synthetic": True,
                    "truth_path": truth_rel.as_posix(),
                    "truth_checksum": FileChecksum.sha256(out / truth_rel),
                }
            )
        manifest_path = out / "manifest.json"
        self.writer.write_json(manifest_path, {"version": 1, "entries": entries})
        return SyntheticDataset(
            manifest_path=manifest_path,
            truth_dir=out / "truth",
            pages=tuple(pages),
        )
