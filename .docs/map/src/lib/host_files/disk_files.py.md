# `src/lib/host_files/disk_files.py`

Writes of file-root files that tell the user's other devices.

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/text_merge.py`](../foundation/text_merge.py.md)
- [`src/lib/host_files/file_roots.py`](file_roots.py.md)
- [`src/lib/storage/changes.py`](../storage/changes.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiskFiles`](#interface-DiskFiles) | class | ×6 | ×10 | Creates and overwrites files under the file roots and records the change. | `src/lib/host_files/disk_files.py:23-68` |

<a id="interface-DiskFiles"></a>

**`DiskFiles`** · `src/lib/host_files/disk_files.py:23-68` · class · ×6 files · ×10 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.
