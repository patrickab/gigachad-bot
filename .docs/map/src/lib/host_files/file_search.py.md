# `src/lib/host_files/file_search.py`

Fuzzy search over the names and paths of all mounted files, run on the host for clients that cannot rank them all.

Consumes:
- The flat listing of all mounted files from the file roots

Provides:
- The best matches of a query as path and name, over all mounts or within one folder
- A way to have the listing ready before the first query

Invariants:
- The ranking is that of the frontend's file pickers (`src/frontend/lib/fuzzy.ts`); change both together, `src/frontend/lib/__tests__/fuzzyCases.json` holds the cases the tests of both languages run

State:
- One listing per set of roots, at most four, in each backend worker's memory

Facts:
- A listing older than 30 s is renewed in a background thread while the old one is still read; one older than 300 s or none makes the search wait for a full walk
- Every query scores all files in a pure-Python loop and replaces the home prefix and lower-cases each path anew
- Walks are serialized by one lock

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/host_files/file_roots.py`](file_roots.py.md)

## Imported by

- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`prepare_search`](#interface-prepare_search) | function | ×1 | ×1 | List the files now, so that the first search need not wait for it. | `src/lib/host_files/file_search.py:67-69` |
| [`search_files`](#interface-search_files) | function | ×1 | ×1 | The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in… | `src/lib/host_files/file_search.py:89-105` |

<a id="interface-prepare_search"></a>

**`prepare_search`** · `src/lib/host_files/file_search.py:67-69` · function · ×1 files · ×1 uses

```python
def prepare_search(roots: FileRoots) -> None
```

List the files now, so that the first search need not wait for it.

<a id="interface-search_files"></a>

**`search_files`** · `src/lib/host_files/file_search.py:89-105` · function · ×1 files · ×1 uses

```python
def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]
```

The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it.
