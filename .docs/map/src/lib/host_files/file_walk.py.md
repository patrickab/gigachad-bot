# `src/lib/host_files/file_walk.py`

Lists a folder's files the way git would ignore them, for the file tree, file lists and search.

Consumes:
- The `.gitignore` files from the listed folder downward

Provides:
- An iterator over the listed files below a folder
- A nested folder and file tree, optionally listing only the opened folders

Invariants:
- Ignored folders are never entered and directory symlinks never followed
- LaTeX build output, linked worktrees below the listed folder, `.git` and `node_modules` are left out

State:
- Compiled `.gitignore` files per process, recompiled when the file's stat changes

Facts:
- One combined regular expression per `.gitignore` filters out unmatched entries before pathspec tests patterns one by one
- The walk is single-threaded Python; on a tree of about 300,000 files it takes seconds

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/host_files/latex.py`](latex.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/schemas.py`](../../backend/routes/schemas.py.md)
- [`src/lib/host_files/file_roots.py`](file_roots.py.md)
- [`src/lib/host_files/wiki_links.py`](wiki_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`walk_files`](#interface-walk_files) | function | ×3 | ×5 | Yield listed files below *base*, skipping ignored entries and not following directory symlinks. | `src/lib/host_files/file_walk.py:168-175` |
| [`build_tree`](#interface-build_tree) | function | ×2 | ×2 | Folder and file nodes below *directory*, folders without listed files pruned. | `src/lib/host_files/file_walk.py:193-214` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_files/file_walk.py:30` |

<a id="interface-walk_files"></a>

**`walk_files`** · `src/lib/host_files/file_walk.py:168-175` · function · ×3 files · ×5 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield listed files below *base*, skipping ignored entries and not following directory symlinks.

<a id="interface-build_tree"></a>

**`build_tree`** · `src/lib/host_files/file_walk.py:193-214` · function · ×2 files · ×2 uses

```python
def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]
```

Folder and file nodes below *directory*, folders without listed files pruned.

With *is_open*, only the folders whose path it accepts have `children`: the others are not listed.

<a id="interface-log"></a>

**`log`** · `src/lib/host_files/file_walk.py:30` · constant · ×0 files · ×0 uses

```python
log
```
