"""Command-line interface for cassiopeia."""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

from cassiopeia import acceptance
from cassiopeia.config import ConfigLoader
from cassiopeia.cues import CueBackendRegistry, UnknownBackendError
from cassiopeia.pdf_io import PageSizeSpec
from cassiopeia.pipeline import rectify_pdf
from cassiopeia.synth import SynthGenerator


def _page_size_arg(value: str):
    try:
        return PageSizeSpec.parse(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _jpeg_quality_arg(value: str) -> int:
    try:
        quality = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid JPEG quality {value!r}") from exc
    if not 1 <= quality <= 100:
        raise argparse.ArgumentTypeError("JPEG quality must be in 1..100")
    return quality


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cassiopeia")
    subparsers = parser.add_subparsers(dest="command", required=True)

    rectify = subparsers.add_parser("rectify", help="Rectify a scanned PDF page by page")
    rectify.add_argument("input", help="Input PDF")
    rectify.add_argument("-o", "--output", required=True, help="Output PDF")
    rectify.add_argument("--log", required=True, help="Per-page JSONL log path")
    rectify.add_argument("--config", default=None, help="Optional TOML config file")
    rectify.add_argument(
        "--page-size",
        type=_page_size_arg,
        default=None,
        help="Override output page size as WxH in mm (e.g. 185x260)",
    )
    rectify.add_argument(
        "--jpeg",
        type=_jpeg_quality_arg,
        default=None,
        help="Enable JPEG (DCT) output for color pages at quality 1..100",
    )
    rectify.add_argument("--demoire", action="store_true", help="Enable demoire")
    rectify.add_argument(
        "--force-model",
        choices=["cylinder", "cone", "general_developable"],
        default=None,
        help="Force a surface model instead of automatic selection",
    )
    rectify.add_argument(
        "--truth", default=None, help="Optional synthetic truth JSON sidecar"
    )

    synth = subparsers.add_parser("synth", help="Generate synthetic deformed pages")
    synth.add_argument("--family", required=True)
    synth.add_argument("--pages", type=int, required=True)
    synth.add_argument("--seed", type=int, required=True)
    synth.add_argument("-o", "--output", required=True)
    synth.add_argument("--truth", required=True)
    synth.add_argument("--width", type=int, default=480)
    synth.add_argument("--height", type=int, default=640)
    synth.add_argument("--content", default="text")

    acceptance.add_subparser(subparsers)

    return parser


def _run_rectify(args, parser) -> int:
    if not Path(args.input).is_file():
        print(f"cassiopeia rectify: input PDF not found: {args.input}", file=sys.stderr)
        return 2
    try:
        config = ConfigLoader.load(args.config)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(f"cassiopeia rectify: cannot load config {args.config!r}: {exc}", file=sys.stderr)
        return 2
    try:
        CueBackendRegistry.get(cfg=config)
    except UnknownBackendError as exc:
        print(f"cassiopeia rectify: {exc}", file=sys.stderr)
        return 2
    try:
        rectify_pdf(
            args.input,
            args.output,
            args.log,
            config,
            page_size=args.page_size,
            jpeg_quality=args.jpeg,
            demoire=args.demoire,
            truth=args.truth,
            force_model=args.force_model,
        )
    except (OSError, ValueError) as exc:
        print(f"cassiopeia rectify: {exc}", file=sys.stderr)
        return 2
    return 0


def _run_synth(args, parser) -> int:
    try:
        SynthGenerator().generate(
            family=args.family,
            pages=args.pages,
            seed=args.seed,
            out_pdf=args.output,
            truth_path=args.truth,
            width=args.width,
            height=args.height,
            content=args.content,
        )
    except (ValueError, OSError) as exc:
        print(f"cassiopeia synth: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "rectify":
        return _run_rectify(args, parser)
    if args.command == "synth":
        return _run_synth(args, parser)
    if args.command == "acceptance":
        return acceptance.run_command(args)

    parser.error(f"unknown command {args.command!r}")
    return 2
