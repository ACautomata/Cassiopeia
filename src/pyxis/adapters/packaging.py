"""Outer adapter: package experiment records into a GitHub Release asset.

Large artifacts (checkpoints and image samples) stay on persistent storage and
are excluded from the archive; the archive manifest records their paths,
sizes and checksums as references. Experiment logs and reports are included.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

from pyxis.adapters.datasets import ensure_output_outside_git
from pyxis.core.data import DataError

CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt")
SAMPLE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".pdf")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _classify(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in CHECKPOINT_SUFFIXES:
        return "checkpoint"
    if suffix in SAMPLE_SUFFIXES:
        return "sample"
    return None


def _run_name(run_dir: Path, used: set[str]) -> str:
    base = run_dir.name or "run"
    name = base
    index = 2
    while name in used:
        name = f"{base}-{index}"
        index += 1
    used.add(name)
    return name


def package_experiment_records(runs, output) -> dict:
    """Bundle run directories into a tar.gz release asset with a manifest."""
    run_dirs = [Path(run) for run in runs]
    if not run_dirs:
        raise DataError("package requires at least one --runs directory")
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            raise DataError(f"run directory not found: {run_dir}")

    output_path = Path(output)
    ensure_output_outside_git(output_path)
    if output_path.suffixes[-2:] != [".tar", ".gz"] and output_path.suffix != ".tgz":
        raise DataError(
            f"package output must be a .tar.gz or .tgz archive, got {output_path}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    included: list[dict] = []
    excluded: list[dict] = []
    used_names: set[str] = set()
    entries: list[tuple[Path, str]] = []
    run_records: list[dict] = []

    for run_dir in run_dirs:
        name = _run_name(run_dir, used_names)
        run_records.append({"name": name, "source_path": str(run_dir)})
        for file_path in sorted(run_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.name.endswith(".tmp"):
                continue
            rel = file_path.relative_to(run_dir).as_posix()
            arcname = f"{name}/{rel}"
            kind = _classify(file_path)
            record = {
                "path": arcname,
                "sha256": _sha256_file(file_path),
                "size_bytes": int(file_path.stat().st_size),
                "source_path": str(file_path),
            }
            if kind is not None:
                record["kind"] = kind
                excluded.append(record)
            else:
                included.append(record)
                entries.append((file_path, arcname))

    manifest = {
        "version": 1,
        "created_by": "pyxis package",
        "runs": run_records,
        "included": included,
        "excluded": excluded,
        "notes": [
            "Included files are experiment logs, configs, metrics and reports.",
            "Excluded checkpoints and image samples stay on persistent storage; "
            "their paths, sizes and checksums are recorded here as references.",
            "Publish this archive as a GitHub Release asset; do not commit "
            "experiment outputs to git.",
        ],
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with tarfile.open(tmp_path, "w:gz") as tar:
        for file_path, arcname in entries:
            tar.add(file_path, arcname=arcname, recursive=False)
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        info.mtime = 0
        tar.addfile(info, io.BytesIO(manifest_bytes))
    tmp_path.replace(output_path)
    return manifest
