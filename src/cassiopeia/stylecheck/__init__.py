"""Style checker for the Cassiopeia repository.

Run ``python -m cassiopeia.stylecheck`` from the repository root (or pass
explicit file/directory paths) to check rules R1, R2, R4 and R6. R6 uses the
``ruff`` executable when it is on PATH (install with ``pip install ruff`` or
``brew install ruff``) and falls back to AST checks when it is unavailable.
"""
