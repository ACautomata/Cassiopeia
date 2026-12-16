"""Outer synthetic-data adapter: deterministic textbook pages with degradations.

This module composes Cassiopeia's flat textbook page renderer and six geometric
deformation families with an ordered chain of photometric degradations. Every
sample carries the exact parameters and truth used to generate it. Synthetic
samples are explicitly marked as synthetic and enter Pyxis through the same
data manifest as real scans; they never enter the frozen real test set.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cassiopeia.synth import deform, page

CONTENTS = page.CONTENTS
GEOMETRY_FAMILIES = deform.FAMILIES
PHOTOMETRIC_KINDS = (
    "shadow",
    "uneven_illumination",
    "show_through",
    "noise",
    "jpeg",
    "moire",
)
DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 640


@dataclass(frozen=True)
class PhotometricOp:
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

    def to_truth_dict(self) -> dict:
        return dict(self.truth)


def _page_seed(seed: int, page_index: int, stream: int) -> int:
    seq = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(page_index), int(stream)])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def _resolve_contents(content: str, count: int) -> list[str]:
    if content == "mixed":
        return [CONTENTS[i % len(CONTENTS)] for i in range(count)]
    if content in CONTENTS:
        return [content] * count
    raise ValueError(
        f"unknown content kind {content!r}; expected one of "
        f"{', '.join(CONTENTS)}, or 'mixed'"
    )


def _resolve_geometry(geometry: str, count: int) -> list[str]:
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


def _resolve_photometric(photometric) -> list[dict]:
    """Normalize a photometric spec to an ordered list of {kind, params|None}."""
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


def _sample_photometric_params(kind: str, rng, width: int, height: int) -> dict:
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


def _normalized_grid(width: int, height: int):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    xn = xx / max(width - 1, 1)
    yn = yy / max(height - 1, 1)
    return xn, yn


def _apply_shadow(image: np.ndarray, params: dict) -> np.ndarray:
    height, width = image.shape[:2]
    xn, _ = _normalized_grid(width, height)
    cx = float(params["center_x_ratio"])
    sigma = max(float(params["sigma_ratio"]), 1e-6)
    strength = float(params["strength"])
    factor = 1.0 - strength * np.exp(-((xn - cx) ** 2) / (2.0 * sigma * sigma))
    out = image.astype(np.float64) * factor[:, :, None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _apply_uneven_illumination(image: np.ndarray, params: dict) -> np.ndarray:
    height, width = image.shape[:2]
    xn, yn = _normalized_grid(width, height)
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


def _apply_show_through(image: np.ndarray, params: dict) -> np.ndarray:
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


def _apply_noise(image: np.ndarray, params: dict) -> np.ndarray:
    rng = np.random.default_rng(int(params["seed"]))
    noise = rng.normal(0.0, float(params["sigma"]), size=image.shape)
    out = image.astype(np.float64) + noise
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _apply_jpeg(image: np.ndarray, params: dict) -> np.ndarray:
    quality = int(params["quality"])
    ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(decoded, dtype=np.uint8)


def _apply_moire(image: np.ndarray, params: dict) -> np.ndarray:
    height, width = image.shape[:2]
    xn, yn = _normalized_grid(width, height)
    theta = math.radians(float(params["angle_deg"]))
    xr = xn * math.cos(theta) + yn * math.sin(theta)
    yr = -xn * math.sin(theta) + yn * math.cos(theta)
    pattern = np.sin(
        2.0 * math.pi
        * (float(params["frequency_x"]) * xr + float(params["frequency_y"]) * yr)
        + float(params["phase"])
    )
    factor = 1.0 + float(params["amplitude"]) * pattern
    out = image.astype(np.float64) * factor[:, :, None]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


_APPLIERS = {
    "shadow": _apply_shadow,
    "uneven_illumination": _apply_uneven_illumination,
    "show_through": _apply_show_through,
    "noise": _apply_noise,
    "jpeg": _apply_jpeg,
    "moire": _apply_moire,
}


def apply_photometric(image: np.ndarray, kind: str, params: dict) -> np.ndarray:
    """Apply one photometric degradation deterministically from exact params."""
    if kind not in _APPLIERS:
        raise ValueError(f"unknown photometric degradation {kind!r}")
    return _APPLIERS[kind](np.asarray(image, dtype=np.uint8), params)


def generate_synthetic_pages(
    *,
    count: int = 1,
    seed: int = 0,
    content: str = "text",
    geometry: str = "none",
    photometric="none",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> list[SyntheticPage]:
    """Generate deterministic synthetic pages (clean source + degraded image)."""
    count = int(count)
    width = int(width)
    height = int(height)
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if width < 64 or height < 64:
        raise ValueError(f"canvas size {width}x{height} is too small (need >= 64 px)")
    contents = _resolve_contents(content, count)
    families = _resolve_geometry(geometry, count)
    op_specs = _resolve_photometric(photometric)

    pages: list[SyntheticPage] = []
    for index, (kind, family) in enumerate(zip(contents, families)):
        source = page.render_flat_page(
            kind, width, height, seed=_page_seed(seed, index, 1)
        )
        image = source.copy()
        geometry_params = {}
        field = None
        degradation_order: list[str] = []
        if family != "none":
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed) & 0xFFFFFFFF, index])
            )
            geometry_params = deform.sample_params(family, rng, width, height)
            deformation = deform.make_deformation(
                family, geometry_params, width, height
            )
            image = deformation.render(source)
            field = deformation.field(deform.FIELD_STEP)
            degradation_order.append(f"geometry:{family}")

        photo_rng = np.random.default_rng(
            np.random.SeedSequence([int(seed) & 0xFFFFFFFF, index, 2])
        )
        photometric_ops: list[PhotometricOp] = []
        photometric_truth: list[dict] = []
        for spec in op_specs:
            op_kind = spec["kind"]
            if spec["params"] is None:
                params = _sample_photometric_params(op_kind, photo_rng, width, height)
            else:
                params = dict(spec["params"])
            image = apply_photometric(image, op_kind, params)
            photometric_ops.append(PhotometricOp(kind=op_kind, params=params))
            photometric_truth.append({"kind": op_kind, "params": params})
            degradation_order.append(op_kind)

        truth = {
            "page_index": index,
            "synthetic": True,
            "content": kind,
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
            )
        )
    return pages


def read_synthetic_truth(path) -> dict:
    """Read a synthetic truth JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class SyntheticDataset:
    """A written synthetic dataset: manifest, truth directory and pages."""

    manifest_path: Path
    truth_dir: Path
    pages: tuple


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def _write_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(
        path, format="PNG", compress_level=6
    )


def write_synthetic_dataset(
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
) -> SyntheticDataset:
    """Generate synthetic pages and write a unified Pyxis data manifest.

    The output directory holds degraded page images (``images/``), clean flat
    reference pages (``references/``), per-page exact truth (``truth/``) and a
    ``manifest.json`` accepted by ``pyxis prepare``. Synthetic entries are
    marked ``synthetic: true`` and grouped under ``synthetic/...`` so they can
    never be confused with real scans or enter the frozen real test set.
    """
    out = Path(out_dir)
    pages = generate_synthetic_pages(
        count=count,
        seed=seed,
        content=content,
        geometry=geometry,
        photometric=photometric,
        width=width,
        height=height,
    )
    entries: list[dict] = []
    for page_spec in pages:
        entry_id = (
            f"synthetic-{int(seed)}-{page_spec.page_index:04d}-"
            f"{page_spec.content}-{page_spec.geometry_family}"
        )
        image_rel = Path("images") / f"{entry_id}.png"
        reference_rel = Path("references") / f"{entry_id}.png"
        truth_rel = Path("truth") / f"{entry_id}.json"
        _write_png(out / image_rel, page_spec.image_rgb)
        _write_png(out / reference_rel, page_spec.source_rgb)
        image_checksum = _sha256_file(out / image_rel)
        reference_checksum = _sha256_file(out / reference_rel)
        truth = dict(page_spec.truth)
        truth.update(
            {
                "id": entry_id,
                "image_checksum": image_checksum,
                "source_checksum": reference_checksum,
            }
        )
        _write_json(out / truth_rel, truth)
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
                    f"{group_prefix}/{page_spec.content}/{page_spec.geometry_family}"
                ),
                "path": image_rel.as_posix(),
                "reference_path": reference_rel.as_posix(),
                "reference_checksum": reference_checksum,
                "usage": "train",
                "split": split,
                "synthetic": True,
                "truth_path": truth_rel.as_posix(),
                "truth_checksum": _sha256_file(out / truth_rel),
            }
        )
    manifest_path = out / "manifest.json"
    _write_json(manifest_path, {"version": 1, "entries": entries})
    return SyntheticDataset(
        manifest_path=manifest_path,
        truth_dir=out / "truth",
        pages=tuple(pages),
    )
