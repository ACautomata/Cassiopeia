## Coding standards

- Before writing or reviewing code, read `CODING_STANDARDS.md`: it lists the Python and architecture hard rules, exemptions, and sources. Rule violations are hard defects; do not skip them because existing code does the same.
- Run the test suite with `PYTHONPATH=src pytest -q`.
- Run the style check with `PYTHONPATH=src python -m cassiopeia.stylecheck`.

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues in `ACautomata/Cassiopeia`, operated through the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: the five canonical triage roles are used as-is (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

single-context: one `GLOSSARY.md` at the repo root, ADRs in `docs/adr/`. See `docs/agents/domain.md`.
