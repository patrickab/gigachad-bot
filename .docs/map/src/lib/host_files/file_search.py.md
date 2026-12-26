# `src/lib/host_files/file_search.py`

Fuzzy search over the names and paths of every file-root file, for clients too slow to load and rank the whole list.

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/host_files/file_roots.py`](file_roots.py.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`prepare_search`](#interface-prepare_search) | function | ×1 | ×1 | Have a listing ready for the searches about to come. | `src/lib/host_files/file_search.py:70-72` |
| [`search_files`](#interface-search_files) | function | ×1 | ×1 | The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in… | `src/lib/host_files/file_search.py:92-108` |

<a id="interface-prepare_search"></a>

**`prepare_search`** · `src/lib/host_files/file_search.py:70-72` · function · ×1 files · ×1 uses

```python
def prepare_search(roots: FileRoots) -> None
```

Have a listing ready for the searches about to come.

<a id="interface-search_files"></a>

**`search_files`** · `src/lib/host_files/file_search.py:92-108` · function · ×1 files · ×1 uses

```python
def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]
```

The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it.
