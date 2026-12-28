# `pyproject.toml`

The Python project definition: backend dependencies, tool settings, and the list of src/lib packages and their borders.

Consumes:
- agent-sandbox from the main branch of a GitHub repository, not from PyPI, as the source the workspace members that need it resolve to
- ty-baseline.json: the type errors ty tolerates
- factory/import_packages.py: the repository's own import-linter contract type packages
- The pyproject.toml of each package folder under src/lib that is a workspace member: the libraries its modules need

Provides:
- The dependency set uv.lock is resolved from
- Lint, import order, type check and test settings for all Python code
- pytest keeps no tmp_path of passed tests, and temp folders of failed ones only of the latest run
- The one list of the packages of src/lib: each package's purpose, interface and internal modules, the packages it may import and whether it uses config
- Import borders import-linter checks: backend may import lib, never the reverse; no import cycles; only a package's interface is imported from outside it
- The gigachad-install command

Invariants:
- Only releases at least 7 days old are resolved, matching the cooldown in .github/dependabot.yml and .npmrc
- Every module under src/lib is named in exactly one package: a new, moved or removed module needs its entry changed, else the check fails
- Each workspace member stands in three places here: the members, the dependencies and the sources; tests/test_package_manifests.py checks it

Facts:
- uv below 0.13 is refused on purpose: 0.12 rewrites uv.lock to an older revision
- The packages of the sandbox-plot group are also written by hand into the plot tool's prompt in genai-host/src/tools/plot.ts
- sandbox-plot is a default group: otherwise a plain uv sync or uv run would remove polars
- Ruff's lint selection has no S (bandit) rules and ignores RUF100, so an unused noqa such as S603 is not reported
- Imports of field types in pydantic models must stay real imports: pydantic resolves annotations at runtime, and ruff is configured for that
- Tests see src as an import root, so they import lib and backend without a prefix
- The repository root is an import root of pytest too: it holds `tests`, and puts a worktree's own `tests` ahead of the main checkout's, which the shared .venv lists
- import-linter ignores TYPE_CHECKING imports on purpose: three cycles exist only through them and are harmless at run time
- import-linter needs src on PYTHONPATH to find lib and backend
- host_files may import storage only for lib.storage.changes.UserScope; the check allows any interface module of storage, so this narrower rule is not enforced
- Workspace members are named one by one because a glob would also match a leftover folder without a manifest; the root depends on each so that a plain uv sync installs what they need
- Without src/lib/*/tests in pytest's testpaths a full run leaves the packages' own tests out without an error

## Directory

- [`.`](../module-map.md)
