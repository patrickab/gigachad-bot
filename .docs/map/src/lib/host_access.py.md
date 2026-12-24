# `src/lib/host_access.py`

Decides which host files privileged logins may open outside their mounted folders: the home directory minus secrets.

Some logins may already run commands as the host user. For them this is no confinement: it keeps credentials from being handed out through the file APIs. It also lets such a login browse the host's folders to pick one to mount.

Consumes:
- Paths already resolved by the caller; symlinks are not followed in the check itself

Provides:
- A yes/no answer whether a path is a credential store or may be opened
- The linked git worktree that holds a path
- The subfolders of any host folder, for picking a new mount

Invariants:
- Access is limited to the home directory, and a credential store inside it is always refused

Facts:
- Pi's credential files are secret in any `.pi` folder and in Pi's agent folder wherever it was moved, also through a symlink
- Secrets are recognized by a fixed list of names; a new tool's credential file is readable until it is added here
- Folder names match case-sensitively, file names in lower case
- Every `.env` and `.env.*` file counts as a secret, example files included
- Folder browsing covers the whole host and does not apply the secret check
- The worktree lookup only checks for a `gitdir:` pointer, so a submodule is accepted as well

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../backend/routes/file_roots.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`host_readable`](#interface-host_readable) | function | ×1 | ×2 | Whether host access may open the resolved *target* outside the roots: under the home directory and no credential store. | `src/lib/host_access.py:52-54` |
| [`linked_worktree_of`](#interface-linked_worktree_of) | function | ×1 | ×1 | The linked git worktree holding *target*: the nearest directory with a `.git` marker, when that marker points at a… | `src/lib/host_access.py:66-72` |
| [`list_directories`](#interface-list_directories) | function | ×1 | ×1 | Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included. | `src/lib/host_access.py:75-86` |
| [`is_secret_path`](#interface-is_secret_path) | function | ×0 | ×0 | Whether the resolved *path* is a credential store: SSH/GPG/cloud keys, browser profiles, token files, env files, omp/Pi… | `src/lib/host_access.py:37-49` |

<a id="interface-host_readable"></a>

**`host_readable`** · `src/lib/host_access.py:52-54` · function · ×1 files · ×2 uses

```python
def host_readable(target: Path) -> bool
```

Whether host access may open the resolved *target* outside the roots: under the home directory and no credential store.

<a id="interface-linked_worktree_of"></a>

**`linked_worktree_of`** · `src/lib/host_access.py:66-72` · function · ×1 files · ×1 uses

```python
def linked_worktree_of(target: Path) -> Path | None
```

The linked git worktree holding *target*: the nearest directory with a `.git` marker, when that marker points at a clone.

<a id="interface-list_directories"></a>

**`list_directories`** · `src/lib/host_access.py:75-86` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included.

- Used to pick a new root, so it browses the whole host, not only registered roots
- Raises NotADirectoryError for a missing or non-directory path, PermissionError when unreadable

<a id="interface-is_secret_path"></a>

**`is_secret_path`** · `src/lib/host_access.py:37-49` · function · ×0 files · ×0 uses

```python
def is_secret_path(path: Path) -> bool
```

Whether the resolved *path* is a credential store: SSH/GPG/cloud keys, browser profiles, token files, env files, omp/Pi keys.
