# `src/lib/host_access.py`

What logins with host access reach outside the file roots: the home directory minus credential stores.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../backend/routes/file_roots.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`host_readable`](#interface-host_readable) | function | ×1 | ×2 | Whether host access may open the resolved *target* outside the roots: under the home directory and no credential store. | `src/lib/host_access.py:45-47` |
| [`linked_worktree_of`](#interface-linked_worktree_of) | function | ×1 | ×1 | The linked git worktree holding *target*: the nearest directory with a `.git` marker, when that marker points at a… | `src/lib/host_access.py:59-65` |
| [`list_directories`](#interface-list_directories) | function | ×1 | ×1 | Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included. | `src/lib/host_access.py:68-79` |
| [`is_secret_path`](#interface-is_secret_path) | function | ×0 | ×0 | Whether *path* is a credential store: SSH/GPG/cloud keys, browser profiles, token files, env files, omp/Pi keys. | `src/lib/host_access.py:30-42` |

<a id="interface-host_readable"></a>

**`host_readable`** · `src/lib/host_access.py:45-47` · function · ×1 files · ×2 uses

```python
def host_readable(target: Path) -> bool
```

Whether host access may open the resolved *target* outside the roots: under the home directory and no credential store.

<a id="interface-linked_worktree_of"></a>

**`linked_worktree_of`** · `src/lib/host_access.py:59-65` · function · ×1 files · ×1 uses

```python
def linked_worktree_of(target: Path) -> Path | None
```

The linked git worktree holding *target*: the nearest directory with a `.git` marker, when that marker points at a clone.

<a id="interface-list_directories"></a>

**`list_directories`** · `src/lib/host_access.py:68-79` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included.

- Used to pick a new root, so it browses the whole host, not only registered roots
- Raises NotADirectoryError for a missing or non-directory path, PermissionError when unreadable

<a id="interface-is_secret_path"></a>

**`is_secret_path`** · `src/lib/host_access.py:30-42` · function · ×0 files · ×0 uses

```python
def is_secret_path(path: Path) -> bool
```

Whether *path* is a credential store: SSH/GPG/cloud keys, browser profiles, token files, env files, omp/Pi keys.
