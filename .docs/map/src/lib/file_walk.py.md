# `src/lib/file_walk.py`

Ignore-aware listing of a directory, as the file tree and the flat file lists show it.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/latex.py`](latex.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/schemas.py`](../backend/routes/schemas.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`build_tree`](#interface-build_tree) | function | ×2 | ×2 | Folder and file nodes below *directory*, folders without listed files pruned. | `src/lib/file_walk.py:130-142` |
| [`walk_files`](#interface-walk_files) | function | ×2 | ×4 | Yield listed files below *base*, skipping ignored entries and not following directory symlinks. | `src/lib/file_walk.py:120-127` |

<a id="interface-build_tree"></a>

**`build_tree`** · `src/lib/file_walk.py:130-142` · function · ×2 files · ×2 uses

```python
def build_tree(directory: Path | str, inherited: _IgnoreLayers = ()) -> list[dict]
```

Folder and file nodes below *directory*, folders without listed files pruned.

<a id="interface-walk_files"></a>

**`walk_files`** · `src/lib/file_walk.py:120-127` · function · ×2 files · ×4 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield listed files below *base*, skipping ignored entries and not following directory symlinks.
