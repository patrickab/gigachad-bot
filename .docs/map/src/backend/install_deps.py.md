# `src/backend/install_deps.py`

Installs Node.js and the locked frontend packages, and repairs outdated lock files in development.
Entry: Command `python src/backend/install_deps.py`

Consumes:
- `uv`, `nodeenv` and npm; `package.json`, lock file and `.npmrc` of the frontend

Provides:
- Operations `frontend` (default) and `python-lock` on the command line
- npm packages installed exactly from the lock, skipped when nothing changed

Invariants:
- With `GIGACHAD_ENV=production` a stale lock is an error and is never rewritten
- Packages are installed with `--ignore-scripts`

State:
- A checksum of the npm inputs inside `node_modules`, which disappears with it

Facts:
- A stale lock is recognised by the exact error texts of `uv` and npm: a changed wording turns the repair into a failure
- Repaired locks must be reviewed and committed by the developer
- A missing npm in the virtual environment prints an error but exits successfully

## Directory

- [`src/backend/`](../backend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NODE_VERSION`](#interface-NODE_VERSION) | constant | ×0 | ×0 |  | `src/backend/install_deps.py:15` |
| [`NPM_INPUTS`](#interface-NPM_INPUTS) | constant | ×0 | ×0 |  | `src/backend/install_deps.py:18` |
| [`NPM_STAMP`](#interface-NPM_STAMP) | constant | ×0 | ×0 |  | `src/backend/install_deps.py:19` |
| [`is_npm_install_current`](#interface-is_npm_install_current) | function | ×0 | ×0 |  | `src/backend/install_deps.py:53-55` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `src/backend/install_deps.py:84-103` |
| [`sync_npm_dependencies`](#interface-sync_npm_dependencies) | function | ×0 | ×0 | Install the locked npm packages unless they are current; outside production a missing or stale lock is repaired. | `src/backend/install_deps.py:58-81` |
| [`sync_python_lock`](#interface-sync_python_lock) | function | ×0 | ×0 | Refresh a stale `uv.lock` without upgrading other dependencies; in production a stale one raises. | `src/backend/install_deps.py:30-42` |

<a id="interface-NODE_VERSION"></a>

**`NODE_VERSION`** · `src/backend/install_deps.py:15` · constant · ×0 files · ×0 uses

```python
NODE_VERSION
```

<a id="interface-NPM_INPUTS"></a>

**`NPM_INPUTS`** · `src/backend/install_deps.py:18` · constant · ×0 files · ×0 uses

```python
NPM_INPUTS
```

<a id="interface-NPM_STAMP"></a>

**`NPM_STAMP`** · `src/backend/install_deps.py:19` · constant · ×0 files · ×0 uses

```python
NPM_STAMP
```

<a id="interface-is_npm_install_current"></a>

**`is_npm_install_current`** · `src/backend/install_deps.py:53-55` · function · ×0 files · ×0 uses

```python
def is_npm_install_current(project_dir: Path) -> bool
```

<a id="interface-main"></a>

**`main`** · `src/backend/install_deps.py:84-103` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-sync_npm_dependencies"></a>

**`sync_npm_dependencies`** · `src/backend/install_deps.py:58-81` · function · ×0 files · ×0 uses

```python
def sync_npm_dependencies(project_dir: Path, npm_path: str) -> None
```

Install the locked npm packages unless they are current; outside production a missing or stale lock is repaired.

<a id="interface-sync_python_lock"></a>

**`sync_python_lock`** · `src/backend/install_deps.py:30-42` · function · ×0 files · ×0 uses

```python
def sync_python_lock(project_dir: Path) -> None
```

Refresh a stale `uv.lock` without upgrading other dependencies; in production a stale one raises.
