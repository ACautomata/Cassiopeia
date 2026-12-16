"""Minimal Pyxis CLI entry point (commands arrive in later tickets)."""

from __future__ import annotations

import argparse
import sys

from pyxis.adapters.datasets import prepare_dataset
from pyxis.core.data import DataError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyxis",
        description="Pyxis: sequential page-restoration agent.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="Validate a data manifest and write deterministic splits"
    )
    prepare.add_argument("--manifest", required=True, help="Data manifest JSON")
    prepare.add_argument("--output", required=True, help="Output directory (outside git)")
    return parser


def _run_prepare(args) -> int:
    try:
        prepare_dataset(args.manifest, args.output)
    except DataError as exc:
        print(f"pyxis prepare: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return _run_prepare(args)
    parser.error(f"unknown command {args.command!r}")
    return 2
