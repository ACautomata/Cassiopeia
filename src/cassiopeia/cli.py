"""Command-line interface for cassiopeia."""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

from cassiopeia.acceptance import AcceptanceCli
from cassiopeia.config import ConfigLoader
from cassiopeia.cues import CueBackendRegistry, UnknownBackendError
from cassiopeia.pdf_io import PageSizeSpec
from cassiopeia.pipeline import PdfRectifier
from cassiopeia.synth import SynthGenerator


class CliArgumentParsers:
    """Argparse type conversions for CLI option values."""

    @staticmethod
    def page_size(value: str):
        try:
            return PageSizeSpec.parse(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc

    @staticmethod
    def jpeg_quality(value: str) -> int:
        try:
            quality = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid JPEG quality {value!r}"
            ) from exc
        if not 1 <= quality <= 100:
            raise argparse.ArgumentTypeError("JPEG quality must be in 1..100")
        return quality


class CliParserBuilder:
    """Build the top-level cassiopeia argument parser."""

    def build(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="cassiopeia")
        subparsers = parser.add_subparsers(dest="command", required=True)

        rectify = subparsers.add_parser(
            "rectify", help="Rectify a scanned PDF page by page"
        )
        rectify.add_argument("input", help="Input PDF")
        rectify.add_argument("-o", "--output", required=True, help="Output PDF")
        rectify.add_argument("--log", required=True, help="Per-page JSONL log path")
        rectify.add_argument("--config", default=None, help="Optional TOML config file")
        rectify.add_argument(
            "--page-size",
            type=CliArgumentParsers.page_size,
            default=None,
            help="Override output page size as WxH in mm (e.g. 185x260)",
        )
        rectify.add_argument(
            "--jpeg",
            type=CliArgumentParsers.jpeg_quality,
            default=None,
            help="Enable JPEG (DCT) output for color pages at quality 1..100",
        )
        rectify.add_argument(
            "--demoire", action="store_true", help="Enable demoire"
        )
        rectify.add_argument(
            "--force-model",
            choices=["cylinder", "cone", "general_developable"],
            default=None,
            help="Force a surface model instead of automatic selection",
        )
        rectify.add_argument(
            "--truth", default=None, help="Optional synthetic truth JSON sidecar"
        )

        synth = subparsers.add_parser(
            "synth", help="Generate synthetic deformed pages"
        )
        synth.add_argument("--family", required=True)
        synth.add_argument("--pages", type=int, required=True)
        synth.add_argument("--seed", type=int, required=True)
        synth.add_argument("-o", "--output", required=True)
        synth.add_argument("--truth", required=True)
        synth.add_argument("--width", type=int, default=480)
        synth.add_argument("--height", type=int, default=640)
        synth.add_argument("--content", default="text")

        AcceptanceCli().add_subparser(subparsers)

        return parser


class RectifyCommand:
    """Run the ``rectify`` subcommand."""

    def run(self, args) -> int:
        if not Path(args.input).is_file():
            print(
                f"cassiopeia rectify: input PDF not found: {args.input}",
                file=sys.stderr,
            )
            return 2
        try:
            config = ConfigLoader.load(args.config)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
            print(
                f"cassiopeia rectify: cannot load config {args.config!r}: {exc}",
                file=sys.stderr,
            )
            return 2
        try:
            CueBackendRegistry.get(cfg=config)
        except UnknownBackendError as exc:
            print(f"cassiopeia rectify: {exc}", file=sys.stderr)
            return 2
        try:
            PdfRectifier(
                config,
                page_size=args.page_size,
                jpeg_quality=args.jpeg,
                demoire=args.demoire,
                truth=args.truth,
                force_model=args.force_model,
            ).rectify(args.input, args.output, args.log)
        except (OSError, ValueError) as exc:
            print(f"cassiopeia rectify: {exc}", file=sys.stderr)
            return 2
        return 0


class SynthCommand:
    """Run the ``synth`` subcommand."""

    def run(self, args) -> int:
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
    parser = CliParserBuilder().build()
    args = parser.parse_args(argv)

    if args.command == "rectify":
        return RectifyCommand().run(args)
    if args.command == "synth":
        return SynthCommand().run(args)
    if args.command == "acceptance":
        return AcceptanceCli().run_command(args)

    parser.error(f"unknown command {args.command!r}")
    return 2
