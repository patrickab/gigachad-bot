# `src/lib/disk_files.py`

Writes of file-root files that tell the user's other devices.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)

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
| [`DiskFiles`](#interface-DiskFiles) | class | ×6 | ×10 | Creates and overwrites files under the file roots and records the change. | `src/lib/disk_files.py:18-46` |

<a id="interface-DiskFiles"></a>

**`DiskFiles`** · `src/lib/disk_files.py:18-46` · class · ×6 files · ×10 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.
