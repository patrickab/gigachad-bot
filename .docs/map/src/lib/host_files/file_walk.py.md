# `src/lib/host_files/file_walk.py`

Ignore-aware listing of a directory, as the file tree and the flat file lists show it.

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
