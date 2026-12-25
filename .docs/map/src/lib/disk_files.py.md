# `src/lib/disk_files.py`

Creates and overwrites files in the user's mounted folders and tells their other devices about it.

File roots are the folders on disk the app may read and write. A write through this module also adds an entry to the user's change log, so other open devices learn that the file changed.

Consumes:
- The file roots decide which paths are allowed and do the actual writing
- The user's change scope supplies the database connection and records the change
- The shared write-over-base rule of the text merge

Provides:
- Exclusive create and overwrite, each followed by one recorded document change
- Recording alone, for callers that already wrote or deleted the files themselves
- A write over a base text, which merges in what the file got since and raises, writing nothing, when that cannot be done

Invariants:
- A change is keyed by the file's path as written on disk, so callers of the record functions must pass the resolved path

Facts:
- The disk write and the change record are not atomic: when recording fails, the file is already written
- Disk files have no version, so their change rows carry none
- Several removals are recorded in one transaction
- The base is compared and the file then replaced in two steps, without a lock: a write by another program in between is lost
- A write over a base recreates a file that is gone

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)
- [`src/lib/text_merge.py`](text_merge.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/file_roots.py`](../backend/routes/file_roots.py.md)
- [`src/backend/routes/latex.py`](../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/document_service.py`](document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiskFiles`](#interface-DiskFiles) | class | ×6 | ×10 | Creates and overwrites files under the file roots and records the change. | `src/lib/disk_files.py:21-63` |

<a id="interface-DiskFiles"></a>

**`DiskFiles`** · `src/lib/disk_files.py:21-63` · class · ×6 files · ×10 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.
