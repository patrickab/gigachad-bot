# `src/backend/install_deps.py`

Dev-time installer of the locked Python and npm dependencies, repairing a stale lock outside production.

Run as a script by deploy/lib.sh (`python-lock`, default `frontend` mode via the `gigachad-install` console script) and by run-backend.sh (`npm` mode for src/c4). No Python module imports it.

Consumes:
- `uv lock --check` / `uv lock`
- `npm ci` / `npm install --package-lock-only` and the npm of the venv's nodeenv
- GIGACHAD_ENV (production refuses lock repair)

Provides:
- `python-lock`, `npm` and `frontend` operations on the command line
- `gigachad-install` console script (pyproject `project.scripts`)

Invariants:
- Lock repair only outside GIGACHAD_ENV=production; a failed command in production raises
- An npm install counts as current while node_modules/.gigachad-npm-inputs.sha256 equals the digest of package.json, package-lock.json and .npmrc

Facts:
- Pins Node 26.10.0 for the nodeenv it installs into the venv

## Directory

- [`src/backend/`](../backend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NODE_VERSION`](#interface-NODE_VERSION) | constant | ×0 | ×0 |  | `src/backend/install_deps.py:10` |
| [`NPM_INPUTS`](#interface-NPM_INPUTS) | constant | ×0 | ×0 |  | `src/backend/install_deps.py:13` |
| [`NPM_STAMP`](#interface-NPM_STAMP) | constant | ×0 | ×0 |  | `src/backend/install_deps.py:14` |
| [`is_npm_install_current`](#interface-is_npm_install_current) | function | ×0 | ×0 | Check that the last successful `npm ci` used the current manifest, lock and `.npmrc`. | `src/backend/install_deps.py:48-51` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `src/backend/install_deps.py:84-103` |
| [`sync_npm_dependencies`](#interface-sync_npm_dependencies) | function | ×0 | ×0 | Install locked npm packages unless current, repairing only missing or stale development locks (one retry). | `src/backend/install_deps.py:54-81` |
| [`sync_python_lock`](#interface-sync_python_lock) | function | ×0 | ×0 | Refresh stale development locks without upgrading unchanged dependencies. | `src/backend/install_deps.py:25-37` |

<a id="interface-NODE_VERSION"></a>

**`NODE_VERSION`** · `src/backend/install_deps.py:10` · constant · ×0 files · ×0 uses

```python
NODE_VERSION
```

<a id="interface-NPM_INPUTS"></a>

**`NPM_INPUTS`** · `src/backend/install_deps.py:13` · constant · ×0 files · ×0 uses

```python
NPM_INPUTS
```

<a id="interface-NPM_STAMP"></a>

**`NPM_STAMP`** · `src/backend/install_deps.py:14` · constant · ×0 files · ×0 uses

```python
NPM_STAMP
```

<a id="interface-is_npm_install_current"></a>

**`is_npm_install_current`** · `src/backend/install_deps.py:48-51` · function · ×0 files · ×0 uses

```python
def is_npm_install_current(project_dir: Path) -> bool
```

Check that the last successful `npm ci` used the current manifest, lock and `.npmrc`.

<a id="interface-main"></a>

**`main`** · `src/backend/install_deps.py:84-103` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-sync_npm_dependencies"></a>

**`sync_npm_dependencies`** · `src/backend/install_deps.py:54-81` · function · ×0 files · ×0 uses

```python
def sync_npm_dependencies(project_dir: Path, npm_path: str = "npm") -> None
```

Install locked npm packages unless current, repairing only missing or stale development locks (one retry).

- `npm ci` rewrites node_modules (25s+ for the frontend), so an unchanged install is kept
- Stamp is written after a successful install and dies with node_modules

<a id="interface-sync_python_lock"></a>

**`sync_python_lock`** · `src/backend/install_deps.py:25-37` · function · ×0 files · ×0 uses

```python
def sync_python_lock(project_dir: Path) -> None
```

Refresh stale development locks without upgrading unchanged dependencies.
