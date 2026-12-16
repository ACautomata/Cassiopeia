"""Data manifest domain model: provenance, licensing, checksums and group splits."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import Enum

import numpy as np


class DataError(ValueError):
    """Raised when a data manifest, checksum or split violates Pyxis data rules."""


class EntryKind(str, Enum):
    PAIRED = "paired"
    UNPAIRED = "unpaired"
    PDF = "pdf"


class LicenseStatus(str, Enum):
    VERIFIED = "verified"
    UNCLEAR = "unclear"
    GATED = "gated"


class Usage(str, Enum):
    TRAIN = "train"
    RESEARCH_EVAL = "research_eval"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_TEXT_FIELDS = (
    "id",
    "source",
    "download_channel",
    "license",
    "terms",
    "checksum",
    "group",
    "path",
)


@dataclass(frozen=True)
class DataEntry:
    """One manifest entry with verifiable provenance and grouping metadata."""

    id: str
    kind: EntryKind
    source: str
    download_channel: str
    license: str
    terms: str
    license_status: LicenseStatus
    checksum: str
    group: str
    path: str
    reference_path: str | None = None
    reference_checksum: str | None = None
    usage: Usage = Usage.TRAIN
    split: Split | None = None
    confirmed: bool = False
    page_range: tuple[int, int] | None = None
    synthetic: bool = False
    truth_path: str | None = None
    truth_checksum: str | None = None
    source_id: str | None = None

    def validate(self) -> None:
        for field_name in _REQUIRED_TEXT_FIELDS:
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise DataError(
                    f"entry {self.id!r}: missing required field {field_name!r}"
                )
        if not _SHA256_RE.match(self.checksum):
            raise DataError(
                f"entry {self.id!r}: field 'checksum' must be a lowercase sha256 hex digest"
            )
        if self.kind is EntryKind.PAIRED:
            if not self.reference_path or not self.reference_path.strip():
                raise DataError(
                    f"entry {self.id!r}: paired entry missing required field 'reference_path'"
                )
            if not self.reference_checksum or not _SHA256_RE.match(
                self.reference_checksum
            ):
                raise DataError(
                    f"entry {self.id!r}: paired entry missing valid 'reference_checksum'"
                )
        else:
            if self.reference_path or self.reference_checksum:
                raise DataError(
                    f"entry {self.id!r}: unpaired entry must not carry a reference page"
                )
        if self.license_status is LicenseStatus.UNCLEAR and self.usage is not Usage.RESEARCH_EVAL:
            raise DataError(
                f"entry {self.id!r}: license is unclear; it cannot be marked trainable "
                "(set usage='research_eval' for local research evaluation only)"
            )
        if self.page_range is not None:
            start, end = self.page_range
            if start < 0 or end <= start:
                raise DataError(
                    f"entry {self.id!r}: invalid page_range {self.page_range!r}"
                )
        if self.synthetic:
            if not self.truth_path or not self.truth_path.strip():
                raise DataError(
                    f"entry {self.id!r}: synthetic entry missing required field 'truth_path'"
                )
            if not self.truth_checksum or not _SHA256_RE.match(self.truth_checksum):
                raise DataError(
                    f"entry {self.id!r}: synthetic entry missing valid 'truth_checksum'"
                )
        elif self.truth_path or self.truth_checksum:
            raise DataError(
                f"entry {self.id!r}: non-synthetic entry must not carry synthetic truth"
            )

    @property
    def is_pending_confirmation(self) -> bool:
        return self.license_status is LicenseStatus.GATED and not self.confirmed


class GroupSplitPlanner:
    """Deterministic group-to-split assignment independent of manifest order.

    Explicit per-entry splits must agree within a group; otherwise the group
    split comes from a stable hash of the group key. Frozen test groups may
    never move out of the test split.
    """

    def split_for_group(self, group: str) -> Split:
        digest = hashlib.sha256(group.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 100
        if bucket < 70:
            return Split.TRAIN
        if bucket < 85:
            return Split.VAL
        return Split.TEST

    def assign(
        self, entries: list[DataEntry], frozen_groups: set[str] | None = None
    ) -> dict[str, Split]:
        active = [
            entry
            for entry in entries
            if entry.usage is Usage.TRAIN and not entry.is_pending_confirmation
        ]
        explicit: dict[str, set[Split]] = {}
        for entry in active:
            if entry.split is not None:
                explicit.setdefault(entry.group, set()).add(entry.split)
        for group, values in explicit.items():
            if len(values) > 1:
                names = ", ".join(sorted(split.value for split in values))
                raise DataError(
                    f"group {group!r} is assigned to multiple splits ({names}); "
                    "a group must stay within one split"
                )
        result: dict[str, Split] = {}
        for group in sorted({entry.group for entry in active}):
            if group in explicit:
                result[group] = next(iter(explicit[group]))
            else:
                result[group] = self.split_for_group(group)
        for group in sorted(frozen_groups or ()):
            if group in result and result[group] is not Split.TEST:
                raise DataError(
                    f"frozen test group {group!r} cannot be assigned to split "
                    f"{result[group].value!r}"
                )
        return result


@dataclass(frozen=True, slots=True)
class UnpairedSample:
    """A real page without a clean reference page.

    The type structurally has no reference field, so unpaired adapters cannot
    leak a reference image through the sample interface.
    """

    id: str
    kind: EntryKind
    group: str
    split: Split
    frozen: bool
    image: np.ndarray
    source: str
    license: str
    checksum: str
    synthetic: bool = False


@dataclass(frozen=True, slots=True)
class PairedSample:
    """A real page with a clean reference page (for paired terminal reward)."""

    id: str
    kind: EntryKind
    group: str
    split: Split
    frozen: bool
    image: np.ndarray
    reference: np.ndarray
    source: str
    license: str
    checksum: str
    reference_checksum: str
    synthetic: bool = False

    def without_reference(self) -> UnpairedSample:
        """Return the reference-free view used by unpaired environments."""
        return UnpairedSample(
            id=self.id,
            kind=self.kind,
            group=self.group,
            split=self.split,
            frozen=self.frozen,
            image=self.image,
            source=self.source,
            license=self.license,
            checksum=self.checksum,
            synthetic=self.synthetic,
        )
