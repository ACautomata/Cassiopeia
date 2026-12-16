"""Minimal Pyxis CLI entry point (commands arrive in later tickets)."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="pyxis",
        description="Pyxis: sequential page-restoration agent.",
    )


def main(argv=None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    return 0
