# `src/lib/disk_files.py`

Creates and overwrites files in the user's mounted folders and tells their other devices about it.

File roots are the folders on disk the app may read and write. A write through this module also adds an entry to the user's change log, so other open devices learn that the file changed.

Consumes:
- The file roots decide which paths are allowed and do the actual writing
- The user's change scope supplies the database connection and records the change
- The shared write-over-base rule of the text merge
- The cross-process file lock

Provides:
- Exclusive create and overwrite, each followed by one recorded document change
- Recording alone, for callers that already wrote or deleted the files themselves
- A write over a base text, which merges in what the file got since and raises, writing nothing, when that cannot be done
- Two writes over a base of one file, also from different worker processes or through a symlink, run one after the other

Invariants:
- A change is keyed by the file's path as written on disk, so callers of the record functions must pass the resolved path
- A write over a base holds the lock named by the resolved path from its read to its file write

Facts:
- The disk write and the change record are not atomic: when recording fails, the file is already written
- Disk files have no version, so their change rows carry none
- Several removals are recorded in one transaction
- Plain writes and programs outside the app take no lock: what they write between the read and the write of a write over a base is lost
- A write over a base blocks its thread while another holds the file's lock, so it must not run on the event loop
- A write over a base recreates a file that is gone

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/file_lock.py`](file_lock.py.md)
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
| [`DiskFiles`](#interface-DiskFiles) | class | ×6 | ×10 | Creates and overwrites files under the file roots and records the change. | `src/lib/disk_files.py:23-68` |

<a id="interface-DiskFiles"></a>

**`DiskFiles`** · `src/lib/disk_files.py:23-68` · class · ×6 files · ×10 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.
