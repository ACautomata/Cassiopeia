"""Outer dataset adapter: manifest parsing, checksum checks and sample loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from pyxis.core.data import (
    DataEntry,
    DataError,
    EntryKind,
    LicenseStatus,
    Split,
    Usage,
    assign_group_splits,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_entry(raw: dict, index: int) -> DataEntry:
    if not isinstance(raw, dict):
        raise DataError(f"manifest entry #{index}: expected an object")
    entry_id = raw.get("id", f"#{index}")
    try:
        kind = EntryKind(raw["kind"])
    except KeyError:
        raise DataError(f"entry {entry_id!r}: missing required field 'kind'") from None
    except ValueError:
        raise DataError(f"entry {entry_id!r}: unknown kind {raw.get('kind')!r}") from None
    try:
        license_status = LicenseStatus(raw["license_status"])
    except KeyError:
        raise DataError(
            f"entry {entry_id!r}: missing required field 'license_status'"
        ) from None
    except ValueError:
        raise DataError(
            f"entry {entry_id!r}: unknown license_status {raw.get('license_status')!r}"
        ) from None
    try:
        usage = Usage(raw.get("usage", "train"))
    except ValueError:
        raise DataError(f"entry {entry_id!r}: unknown usage {raw.get('usage')!r}") from None
    split = None
    if raw.get("split") is not None:
        try:
            split = Split(raw["split"])
        except ValueError:
            raise DataError(f"entry {entry_id!r}: unknown split {raw.get('split')!r}") from None
    page_range = raw.get("page_range")
    if page_range is not None:
        if not isinstance(page_range, (list, tuple)) or len(page_range) != 2:
            raise DataError(f"entry {entry_id!r}: page_range must be [start, end]")
        try:
            page_range = (int(page_range[0]), int(page_range[1]))
        except (TypeError, ValueError):
            raise DataError(
                f"entry {entry_id!r}: page_range must contain integers"
            ) from None

    entry = DataEntry(
        id=str(raw.get("id", "")),
        kind=kind,
        source=str(raw.get("source", "")),
        download_channel=str(raw.get("download_channel", "")),
        license=str(raw.get("license", "")),
        terms=str(raw.get("terms", "")),
        license_status=license_status,
        checksum=str(raw.get("checksum", "")),
        group=str(raw.get("group", "")),
        path=str(raw.get("path", "")),
        reference_path=(
            None
            if raw.get("reference_path") is None
            else str(raw.get("reference_path"))
        ),
        reference_checksum=(
            None
            if raw.get("reference_checksum") is None
            else str(raw.get("reference_checksum"))
        ),
        usage=usage,
        split=split,
        confirmed=bool(raw.get("confirmed", False)),
        page_range=page_range,
        synthetic=bool(raw.get("synthetic", False)),
        truth_path=(
            None if raw.get("truth_path") is None else str(raw.get("truth_path"))
        ),
        truth_checksum=(
            None
            if raw.get("truth_checksum") is None
            else str(raw.get("truth_checksum"))
        ),
    )
    entry.validate()
    return entry


def load_manifest(manifest_path) -> tuple[list[DataEntry], Path]:
    path = Path(manifest_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DataError(f"cannot read manifest {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DataError(f"manifest {path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
        raise DataError(f"manifest {path}: expected an object with an 'entries' list")
    entries = [_parse_entry(raw, index) for index, raw in enumerate(payload["entries"])]
    seen: set[str] = set()
    for entry in entries:
        if entry.id in seen:
            raise DataError(f"duplicate manifest entry id {entry.id!r}")
        seen.add(entry.id)
    return entries, path.resolve().parent


def verify_entry_files(entry: DataEntry, base_dir: Path) -> None:
    if entry.is_pending_confirmation:
        return
    primary = base_dir / entry.path
    if not primary.is_file():
        raise DataError(f"entry {entry.id!r}: file not found: {primary}")
    actual = _sha256_file(primary)
    if actual != entry.checksum:
        raise DataError(
            f"entry {entry.id!r}: checksum mismatch for {entry.path} "
            f"(expected {entry.checksum}, got {actual})"
        )
    if entry.kind is EntryKind.PAIRED:
        reference = base_dir / entry.reference_path
        if not reference.is_file():
            raise DataError(f"entry {entry.id!r}: reference file not found: {reference}")
        actual_ref = _sha256_file(reference)
        if actual_ref != entry.reference_checksum:
            raise DataError(
                f"entry {entry.id!r}: reference checksum mismatch for {entry.reference_path} "
                f"(expected {entry.reference_checksum}, got {actual_ref})"
            )
    if entry.synthetic:
        truth = base_dir / entry.truth_path
        if not truth.is_file():
            raise DataError(f"entry {entry.id!r}: truth file not found: {truth}")
        actual_truth = _sha256_file(truth)
        if actual_truth != entry.truth_checksum:
            raise DataError(
                f"entry {entry.id!r}: truth checksum mismatch for {entry.truth_path} "
                f"(expected {entry.truth_checksum}, got {actual_truth})"
            )


def _find_git_root(path: Path) -> Path | None:
    current = path.resolve()
    while True:
        if (current / ".git").exists():
            return current
        if current.parent == current:
            return None
        current = current.parent


def ensure_output_outside_git(output_dir) -> None:
    """Refuse to write prepare artifacts into a non-ignored git worktree path."""
    import subprocess

    path = Path(output_dir).resolve()
    root = _find_git_root(path)
    if root is None:
        return
    try:
        rel = path.relative_to(root)
    except ValueError:
        return
    proc = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "-q", "--", str(rel)],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise DataError(
            f"output directory {output_dir} is inside git repository {root} and is "
            "not ignored; write prepare artifacts outside the repository or into a "
            "gitignored directory"
        )


def _entry_summary(entry: DataEntry, split: Split) -> dict:
    return {
        "id": entry.id,
        "kind": entry.kind.value,
        "group": entry.group,
        "split": split.value,
        "checksum": entry.checksum,
        "reference_checksum": entry.reference_checksum,
        "path": entry.path,
        "reference_path": entry.reference_path,
        "source": entry.source,
        "download_channel": entry.download_channel,
        "license": entry.license,
        "terms": entry.terms,
        "license_status": entry.license_status.value,
        "usage": entry.usage.value,
        "synthetic": entry.synthetic,
        "truth_path": entry.truth_path,
        "truth_checksum": entry.truth_checksum,
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _read_frozen_test(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"cannot read frozen test set {path}: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or not isinstance(payload.get("entries"), list)
    ):
        raise DataError(f"frozen test set {path} has an unsupported format")
    return payload


def _frozen_entry(entry: DataEntry) -> dict:
    return {
        "id": entry.id,
        "group": entry.group,
        "checksum": entry.checksum,
        "reference_checksum": entry.reference_checksum,
    }


def _frozen_payload(entries: list[DataEntry]) -> dict:
    return {
        "version": 1,
        "entries": [_frozen_entry(entry) for entry in sorted(entries, key=lambda e: e.id)],
    }


def prepare_dataset(manifest_path, output_dir) -> dict:
    """Validate manifest + checksums and write deterministic split artifacts."""
    entries, base_dir = load_manifest(manifest_path)
    for entry in entries:
        verify_entry_files(entry, base_dir)
    output = Path(output_dir)
    ensure_output_outside_git(output)

    freeze_path = output / "frozen_test.json"
    existing_frozen = _read_frozen_test(freeze_path)
    frozen_groups = (
        {item["group"] for item in existing_frozen["entries"]}
        if existing_frozen is not None
        else set()
    )
    group_splits = assign_group_splits(entries, frozen_groups)
    group_synthetic: dict[str, set[bool]] = {}
    for entry in entries:
        if entry.usage is Usage.TRAIN and not entry.is_pending_confirmation:
            group_synthetic.setdefault(entry.group, set()).add(entry.synthetic)
    for group, flags in group_synthetic.items():
        if len(flags) > 1:
            raise DataError(
                f"group {group!r} mixes synthetic and real entries; "
                "synthetic data must stay in its own groups"
            )
    for entry in entries:
        if (
            entry.synthetic
            and entry.usage is Usage.TRAIN
            and not entry.is_pending_confirmation
            and group_splits[entry.group] is Split.TEST
        ):
            raise DataError(
                f"entry {entry.id!r}: synthetic entries cannot enter the test split; "
                "use train or val (synthetic data is not a real test result)"
            )
    splits: dict[str, list[dict]] = {split.value: [] for split in Split}
    research_eval: list[dict] = []
    pending: list[dict] = []
    paired_test_entries: list[DataEntry] = []
    for entry in sorted(entries, key=lambda item: item.id):
        if entry.is_pending_confirmation:
            pending.append(
                {
                    "id": entry.id,
                    "group": entry.group,
                    "reason": "license gated; awaiting explicit confirmation",
                }
            )
            continue
        if entry.usage is Usage.RESEARCH_EVAL:
            research_eval.append(_entry_summary(entry, Split.TEST))
            continue
        split = group_splits[entry.group]
        splits[split.value].append(_entry_summary(entry, split))
        if (
            split is Split.TEST
            and entry.kind is EntryKind.PAIRED
            and not entry.synthetic
        ):
            paired_test_entries.append(entry)

    frozen_payload = _frozen_payload(paired_test_entries)
    if existing_frozen is not None and existing_frozen != frozen_payload:
        raise DataError(
            f"frozen test set changed: {freeze_path} records a different set of "
            "paired test entries/checksums; frozen test data must not change"
        )
    frozen_ids = {item["id"] for item in frozen_payload["entries"]}
    for name in ("train", "val"):
        leaked = frozen_ids & {item["id"] for item in splits[name]}
        if leaked:
            raise DataError(
                f"frozen test entries must not appear in {name}: {sorted(leaked)}"
            )

    payload = {
        "version": 1,
        "splits": splits,
        "research_eval": research_eval,
        "pending_confirmation": pending,
    }
    _write_json(output / "splits.json", payload)
    _write_json(freeze_path, frozen_payload)
    return payload


def _load_image_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))


def _load_pdf_pages(path: Path, page_range: tuple[int, int] | None) -> list[np.ndarray]:
    import pymupdf

    from cassiopeia.pdf_io import ImageDecodeError, extract_page_raster

    doc = pymupdf.open(str(path))
    try:
        start, end = (0, len(doc)) if page_range is None else page_range
        end = min(end, len(doc))
        pages: list[np.ndarray] = []
        for index in range(start, end):
            page = doc[index]
            try:
                raster = extract_page_raster(doc, page, {"min_page_coverage": 0.5})
            except ImageDecodeError:
                raster = None
            if raster is not None:
                rgb = raster.rgb
            else:
                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(150.0 / 72.0, 150.0 / 72.0), alpha=False
                )
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )[:, :, :3].copy()
            pages.append(np.ascontiguousarray(rgb, dtype=np.uint8))
        return pages
    finally:
        doc.close()


def _samples_for_entry(entry: DataEntry, base_dir: Path, split: Split):
    from pyxis.core.data import PairedSample, UnpairedSample

    frozen = split is Split.TEST and entry.kind is EntryKind.PAIRED
    if entry.kind is EntryKind.PAIRED:
        return [
            PairedSample(
                id=entry.id,
                kind=entry.kind,
                group=entry.group,
                split=split,
                frozen=frozen,
                image=_load_image_rgb(base_dir / entry.path),
                reference=_load_image_rgb(base_dir / entry.reference_path),
                source=entry.source,
                license=entry.license,
                checksum=entry.checksum,
                reference_checksum=entry.reference_checksum,
                synthetic=entry.synthetic,
            )
        ]
    if entry.kind is EntryKind.UNPAIRED:
        return [
            UnpairedSample(
                id=entry.id,
                kind=entry.kind,
                group=entry.group,
                split=split,
                frozen=False,
                image=_load_image_rgb(base_dir / entry.path),
                source=entry.source,
                license=entry.license,
                checksum=entry.checksum,
            )
        ]
    pages = _load_pdf_pages(base_dir / entry.path, entry.page_range)
    return [
        UnpairedSample(
            id=f"{entry.id}#page{index}",
            kind=entry.kind,
            group=entry.group,
            split=split,
            frozen=False,
            image=page,
            source=entry.source,
            license=entry.license,
            checksum=entry.checksum,
            synthetic=entry.synthetic,
        )
        for index, page in enumerate(pages)
    ]


def load_prepared_samples(manifest_path, output_dir, split) -> list:
    """Load samples for one split from a prepared manifest, enforcing the freeze."""
    requested = Split(split)
    entries, base_dir = load_manifest(manifest_path)
    for entry in entries:
        verify_entry_files(entry, base_dir)
    output = Path(output_dir)
    freeze_path = output / "frozen_test.json"
    existing_frozen = _read_frozen_test(freeze_path)
    if existing_frozen is None:
        raise DataError(
            f"prepared output {output} has no frozen_test.json; run `pyxis prepare` first"
        )
    frozen_groups = {item["group"] for item in existing_frozen["entries"]}
    group_splits = assign_group_splits(entries, frozen_groups)
    paired_test_entries = [
        entry
        for entry in entries
        if entry.usage is Usage.TRAIN
        and not entry.is_pending_confirmation
        and group_splits[entry.group] is Split.TEST
        and entry.kind is EntryKind.PAIRED
        and not entry.synthetic
    ]
    if existing_frozen != _frozen_payload(paired_test_entries):
        raise DataError(
            f"frozen test set in {freeze_path} does not match the manifest; "
            "re-run `pyxis prepare` after reviewing frozen test changes"
        )
    samples = []
    for entry in sorted(entries, key=lambda item: item.id):
        if entry.usage is not Usage.TRAIN or entry.is_pending_confirmation:
            continue
        if group_splits[entry.group] is not requested:
            continue
        samples.extend(_samples_for_entry(entry, base_dir, requested))
    return samples
