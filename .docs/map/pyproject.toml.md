# `pyproject.toml`

The Python project definition: backend dependencies, supply-chain rules, and settings of lint, types, imports and tests.

Consumes:
- agent-sandbox from the main branch of a GitHub repository, not from PyPI
- ty-baseline.json: the type errors ty tolerates

Provides:
- The dependency set uv.lock is resolved from
- Lint, import order, type check and test settings for all Python code
- The package boundary import-linter checks: backend may import lib, never the reverse, and neither holds import cycles
- The `gigachad-install` command

Invariants:
- Only releases at least 7 days old are resolved, matching the cooldown in .github/dependabot.yml and .npmrc
- The `sandbox-plot` group is the list of packages the sandbox plot tool offers in its prompt: lib/sandbox_plot.py reads it from this file

Facts:
- uv below 0.13 is refused on purpose: 0.12 rewrites uv.lock to an older revision
- `ddgs` is listed because GPT-Researcher imports it but declares only its old name
- `sandbox-plot` is a default group: otherwise a plain `uv sync` or `uv run` would remove polars
- Imports of field types in pydantic models must stay real imports: pydantic resolves annotations at runtime, and ruff is configured for that
- Tests see `src` as an import root, so they import `lib` and `backend` without a prefix
- import-linter ignores `TYPE_CHECKING` imports on purpose: three cycles exist only through them and are harmless at run time
- import-linter needs `src` on PYTHONPATH to find `lib` and `backend`

## Directory

- [`.`](../module-map.md)
