"""Outer real-data source catalog, manifest templates and frozen candidates.

This module records verifiable provenance metadata for the real data sources
named by the Pyxis spec without downloading any copyrighted data. It also
marks DocUNet and DocReal as frozen real geometry test candidates that must not
enter training or threshold tuning, and provides a manifest template builder so
licensed local copies can be admitted through ``pyxis prepare``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from pyxis.core.data import DataError, EntryKind, LicenseStatus, Usage


@dataclass(frozen=True)
class DataSource:
    """Provenance and usage policy for one real or local data source."""

    id: str
    name: str
    kind: EntryKind
    role: str
    source_url: str
    download_channel: str
    license: str
    terms: str
    license_status: LicenseStatus
    usage_policy: str
    trainable: bool
    frozen_test_candidate: bool
    physical_basis: str
    notes: str

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["kind"] = self.kind.value
        payload["license_status"] = self.license_status.value
        return payload


class RealSourceCatalog:
    """Catalog of real data sources and frozen geometry test candidates."""

    def __init__(self):
        self._sources = (
            DataSource(
                id="local_real_paired",
                name="Licensed local real paired pages",
                kind=EntryKind.PAIRED,
                role="real_paired_train",
                source_url="local://licensed-paired-pages",
                download_channel="local licensed copy; checksum recorded per entry",
                license="per-document license recorded in manifest",
                terms="verify license per document before training",
                license_status=LicenseStatus.VERIFIED,
                usage_policy="train",
                trainable=True,
                frozen_test_candidate=False,
                physical_basis="real scanned reprint-edition pages with clean reference",
                notes="first-batch real paired intake; do not redistribute restricted data",
            ),
            DataSource(
                id="reprint_textbook_pdf",
                name="Existing reprint-edition textbook PDFs",
                kind=EntryKind.PDF,
                role="real_unpaired_scan",
                source_url="local://reprint-textbook-pdf",
                download_channel="local licensed PDF copy; page range recorded per entry",
                license="local licensed copy; verify per document",
                terms="local research use; keep source document id for group splits",
                license_status=LicenseStatus.VERIFIED,
                usage_policy="train",
                trainable=True,
                frozen_test_candidate=False,
                physical_basis="real scanned reprint-edition textbook pages",
                notes="unpaired source; pages are grouped by source document id",
            ),
            DataSource(
                id="local_real_unpaired",
                name="Licensed local real unpaired scans",
                kind=EntryKind.UNPAIRED,
                role="real_unpaired_scan",
                source_url="local://licensed-unpaired-scans",
                download_channel="local licensed copy; checksum recorded per entry",
                license="per-document license recorded in manifest",
                terms="verify license per document before training",
                license_status=LicenseStatus.VERIFIED,
                usage_policy="train",
                trainable=True,
                frozen_test_candidate=False,
                physical_basis="real scanned pages without clean reference",
                notes="unpaired intake; sample type has no reference field",
            ),
            DataSource(
                id="uvdoc",
                name="UVDoc",
                kind=EntryKind.PAIRED,
                role="geometry_paired_candidate",
                source_url="https://github.com/tanguymagne/UVDoc",
                download_channel="official release (verify terms before download)",
                license="to be verified against official repository terms",
                terms="physical-basis paired dewarping dataset; verify before use",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="research_eval",
                trainable=False,
                frozen_test_candidate=False,
                physical_basis="physically rendered / captured document dewarping pairs",
                notes="pending license verification; not auto-trainable",
            ),
            DataSource(
                id="doc3d",
                name="Doc3D",
                kind=EntryKind.PAIRED,
                role="geometry_paired_candidate",
                source_url="https://github.com/doc3d/doc3d-data",
                download_channel="official release (verify terms before download)",
                license="to be verified against official repository terms",
                terms="physical-basis document dewarping dataset; verify before use",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="research_eval",
                trainable=False,
                frozen_test_candidate=False,
                physical_basis="physically rendered document dewarping pairs",
                notes="pending license verification; not auto-trainable",
            ),
            DataSource(
                id="book100",
                name="Book100",
                kind=EntryKind.PAIRED,
                role="geometry_paired_candidate",
                source_url="https://github.com/cvlab-stonybrook/LearningToRectify",
                download_channel="official release (verify terms before download)",
                license="to be verified against official repository terms",
                terms="book page dewarping dataset; verify before use",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="research_eval",
                trainable=False,
                frozen_test_candidate=False,
                physical_basis="real book page captures with geometric ground truth",
                notes="pending license verification; not auto-trainable",
            ),
            DataSource(
                id="book3d",
                name="Book3D",
                kind=EntryKind.PAIRED,
                role="geometry_paired_candidate",
                source_url="https://github.com/cvlab-stonybrook/LearningToRectify",
                download_channel="official release (verify terms before download)",
                license="to be verified against official repository terms",
                terms="book page dewarping dataset; verify before use",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="research_eval",
                trainable=False,
                frozen_test_candidate=False,
                physical_basis="real book page captures with geometric ground truth",
                notes="pending license verification; not auto-trainable",
            ),
            DataSource(
                id="docunet",
                name="DocUNet",
                kind=EntryKind.PAIRED,
                role="frozen_real_geometry_test_candidate",
                source_url="https://www3.cs.stonybrook.edu/~cvl/docunet.html",
                download_channel="official release (frozen test candidate; no training download)",
                license="research evaluation terms; do not redistribute",
                terms="frozen real geometry test candidate; never train or tune thresholds on it",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="frozen_test",
                trainable=False,
                frozen_test_candidate=True,
                physical_basis="real photographed book pages with geometric ground truth",
                notes="frozen real geometry test candidate; excluded from training and tuning",
            ),
            DataSource(
                id="docreal",
                name="DocReal",
                kind=EntryKind.PAIRED,
                role="frozen_real_geometry_test_candidate",
                source_url="https://github.com/ZZZHANG-jx/DocReal",
                download_channel="official release (frozen test candidate; no training download)",
                license="research evaluation terms; do not redistribute",
                terms="frozen real geometry test candidate; never train or tune thresholds on it",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="frozen_test",
                trainable=False,
                frozen_test_candidate=True,
                physical_basis="real document photos with geometric ground truth",
                notes="frozen real geometry test candidate; excluded from training and tuning",
            ),
            DataSource(
                id="sd7k",
                name="SD7K",
                kind=EntryKind.PAIRED,
                role="photometric_paired_candidate",
                source_url="https://github.com/huawei-noah/SD7K",
                download_channel="official release (verify terms before download)",
                license="to be verified against official repository terms",
                terms="shadow-removal paired dataset; decide research training vs local eval after verification",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="research_eval",
                trainable=False,
                frozen_test_candidate=False,
                physical_basis="paired shadowed and shadow-free document images",
                notes="pending license verification; not auto-trainable",
            ),
            DataSource(
                id="rdd",
                name="RDD",
                kind=EntryKind.PAIRED,
                role="photometric_paired_candidate",
                source_url="https://github.com/zhuyr97/RDD",
                download_channel="official release (verify terms before download)",
                license="to be verified against official repository terms",
                terms="document shadow removal paired dataset; verify before use",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="research_eval",
                trainable=False,
                frozen_test_candidate=False,
                physical_basis="paired document shadow images",
                notes="pending license verification; not auto-trainable",
            ),
            DataSource(
                id="realdae",
                name="RealDAE",
                kind=EntryKind.PAIRED,
                role="photometric_paired_candidate",
                source_url="https://github.com/mingcv/RealDAE",
                download_channel="official release (verify terms before download)",
                license="to be verified against official repository terms",
                terms="document enhancement paired dataset; verify before use",
                license_status=LicenseStatus.UNCLEAR,
                usage_policy="research_eval",
                trainable=False,
                frozen_test_candidate=False,
                physical_basis="paired real document enhancement images",
                notes="pending license verification; not auto-trainable",
            ),
        )

    def sources(self) -> tuple[DataSource, ...]:
        return self._sources

    def frozen_geometry_candidates(self) -> tuple[DataSource, ...]:
        return tuple(source for source in self._sources if source.frozen_test_candidate)

    def get(self, source_id: str) -> DataSource | None:
        for source in self._sources:
            if source.id == source_id:
                return source
        return None

    def as_dict(self) -> dict:
        return {
            "version": 1,
            "sources": [source.as_dict() for source in self._sources],
            "frozen_geometry_candidates": [
                source.id for source in self.frozen_geometry_candidates()
            ],
            "notes": [
                "Metadata only; no copyrighted data is downloaded or stored.",
                "Unclear or gated sources stay out of trainable splits until verified.",
                "DocUNet and DocReal are frozen real geometry test candidates and "
                "must not be used for training or threshold tuning.",
            ],
        }


class SourcePolicyValidator:
    """Validate manifest entries that reference a catalogued real data source."""

    def __init__(self, catalog: RealSourceCatalog | None = None):
        self.catalog = catalog or RealSourceCatalog()

    def validate_entry(self, entry) -> None:
        source_id = getattr(entry, "source_id", None)
        if not source_id:
            return
        source = self.catalog.get(source_id)
        if source is None:
            raise DataError(
                f"entry {entry.id!r}: unknown source_id {source_id!r}; "
                f"known sources: {', '.join(item.id for item in self.catalog.sources())}"
            )
        if entry.usage is not Usage.TRAIN:
            return
        if source.frozen_test_candidate:
            raise DataError(
                f"entry {entry.id!r}: source {source_id!r} is a frozen real geometry "
                "test candidate and cannot be used for training"
            )
        if not source.trainable:
            raise DataError(
                f"entry {entry.id!r}: source {source_id!r} is not trainable until its "
                "license/terms are verified (use usage='research_eval' for local "
                "research evaluation only)"
            )


class ManifestTemplateBuilder:
    """Build manifest entries with provenance fields from the source catalog."""

    def __init__(self, catalog: RealSourceCatalog | None = None):
        self.catalog = catalog or RealSourceCatalog()

    def entry_for(
        self,
        source_id: str,
        *,
        id: str,
        group: str,
        path: str,
        checksum: str,
        reference_path: str | None = None,
        reference_checksum: str | None = None,
        page_range=None,
        confirmed: bool = False,
        usage: str | None = None,
    ) -> dict:
        source = self.catalog.get(source_id)
        if source is None:
            raise DataError(f"unknown source_id {source_id!r}")
        resolved_usage = Usage(usage) if usage is not None else (
            Usage.TRAIN if source.trainable else Usage.RESEARCH_EVAL
        )
        if resolved_usage is Usage.TRAIN and not source.trainable:
            raise DataError(
                f"source {source_id!r} is not trainable; use usage='research_eval'"
            )
        entry = {
            "id": id,
            "kind": source.kind.value,
            "source_id": source.id,
            "source": f"{source.name} ({source.source_url})",
            "download_channel": source.download_channel,
            "license": source.license,
            "terms": source.terms,
            "license_status": source.license_status.value,
            "checksum": checksum,
            "group": group,
            "path": path,
            "usage": resolved_usage.value,
            "confirmed": bool(confirmed),
        }
        if reference_path is not None:
            entry["reference_path"] = reference_path
        if reference_checksum is not None:
            entry["reference_checksum"] = reference_checksum
        if page_range is not None:
            entry["page_range"] = list(page_range)
        return entry
