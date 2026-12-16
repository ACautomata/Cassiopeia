# Cassiopeia

Document rectification pipeline for scanned PDFs: flat homography, cylindrical /
cone / general-developable unrolling, crease split-and-stitch, photometric
cleanup, and per-page JSONL diagnostics.

## Usage

Run from the repository with `PYTHONPATH=src` (or install the package).

Generate a synthetic six-family test PDF with its truth sidecar:

```bash
python -m cassiopeia synth --family all --pages 18 --seed 0 \
    -o synth.pdf --truth synth.truth.json
```

Rectify a PDF with the built-in defaults (no `--config` needed):

```bash
python -m cassiopeia rectify synth.pdf -o rectified.pdf \
    --log log.jsonl --truth synth.truth.json
```

### Acceptance report (T10, issue #12)

Run the six-family mixed synthetic set through the real CLI with the default
configuration and write `acceptance_report.json` and `acceptance_report.md`:

```bash
python -m cassiopeia acceptance --workdir out/acceptance --pages 18 --seed 0
```

Pass `--sample path/to/sample.pdf` to record the 20-page manual spot-check
checklist; without a sample the report records the check as a TODO. The command
exits 0 when all acceptance criteria pass, 1 when any fails, and 2 on errors.
Criteria and targets (isometric-deviation ratio >= 95%, classification accuracy
>= 95%, quality improvement on every page, complete log schema, 1:1 page/log
counts) are configured under `[acceptance]` in `config/default.toml`.
