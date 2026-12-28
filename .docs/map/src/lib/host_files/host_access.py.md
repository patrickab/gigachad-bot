# `src/lib/host_files/host_access.py`

Decides which host files privileged logins may open outside their mounted folders: all but secrets and system folders.

Some logins may already run commands as the host user. For them this is no confinement: it keeps credentials, the app's own included, from being handed out through the file APIs. It also lets such a login browse the host's folders to pick one to mount.

Consumes:
- Paths already resolved by the caller; symlinks are not followed in the check itself

Provides:
- A yes/no answer whether a path is a credential store
- A yes/no answer whether host access may open a path
- The linked git worktree or submodule that holds a path
- The subfolders of any host folder, for picking a new mount

Invariants:
- The may-be-opened answer is no for credential stores and for `/proc`, `/sys`, `/dev` and `/run` except `/run/media`; it is not limited to the home directory
- The worktree or submodule lookup applies neither limit

Facts:
- Secrets are recognized by a fixed list of names; a new token file of the app or credential file of a tool is readable until it is added here
- The app's token files count anywhere below a folder `gigachad-bot`, its environment file and the backups beside it only directly in one
- A secret file moved to another place by an environment variable is recognized only while its name and folder match the list
- Folder names match case-sensitively, file names in lower case
- Every `.env` and `.env.*` file counts as a secret, example files included
- Folder browsing covers the whole host and does not apply the secret check
- The worktree lookup only checks for a `gitdir:` pointer, which is why it accepts submodules

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/lib/host_files/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`host_readable`](#interface-host_readable) | function | ×1 | ×3 | Whether host access may open the resolved *target* outside the roots. | `src/lib/host_files/host_access.py:71-73` |
| [`list_directories`](#interface-list_directories) | function | ×1 | ×1 | The resolved *path* anywhere on the host, `~` expanded, and the names of its subdirectories, hidden ones included. | `src/lib/host_files/host_access.py:93-100` |
| [`worktree_or_submodule_of`](#interface-worktree_or_submodule_of) | function | ×1 | ×1 | The linked git worktree or submodule that holds *target*, None in a clone or outside git. | `src/lib/host_files/host_access.py:84-90` |
| [`is_secret_path`](#interface-is_secret_path) | function | ×0 | ×0 | Whether the resolved *path* holds credentials: keys, tokens, browser profiles, environment files or shell histories. | `src/lib/host_files/host_access.py:42-64` |

<a id="interface-host_readable"></a>

**`host_readable`** · `src/lib/host_files/host_access.py:71-73` · function · ×1 files · ×3 uses

```python
def host_readable(target: Path) -> bool
```

Whether host access may open the resolved *target* outside the roots.

<a id="interface-list_directories"></a>

**`list_directories`** · `src/lib/host_files/host_access.py:93-100` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

The resolved *path* anywhere on the host, `~` expanded, and the names of its subdirectories, hidden ones included.

<a id="interface-worktree_or_submodule_of"></a>

**`worktree_or_submodule_of`** · `src/lib/host_files/host_access.py:84-90` · function · ×1 files · ×1 uses

```python
def worktree_or_submodule_of(target: Path) -> Path | None
```

The linked git worktree or submodule that holds *target*, None in a clone or outside git.

<a id="interface-is_secret_path"></a>

**`is_secret_path`** · `src/lib/host_files/host_access.py:42-64` · function · ×0 files · ×0 uses

```python
def is_secret_path(path: Path) -> bool
```

Whether the resolved *path* holds credentials: keys, tokens, browser profiles, environment files or shell histories.
