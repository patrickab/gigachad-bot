# `src/lib/host_files/disk_files.py`

Writes files in the mounted folders and records each change for the user's other devices.

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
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
- [`src/lib/host_files/latex.py`](latex.py.md)
- [`src/lib/host_files/latex_references.py`](latex_references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiskFiles`](#interface-DiskFiles) | class | ×6 | ×13 |  | `src/lib/host_files/disk_files.py:44-86` |
| [`rewrite_text`](#interface-rewrite_text) | function | ×2 | ×3 | Replace the UTF-8 text of *path* with what *change* makes of it, returning whether it differs. | `src/lib/host_files/disk_files.py:25-41` |

<a id="interface-DiskFiles"></a>

**`DiskFiles`** · `src/lib/host_files/disk_files.py:44-86` · class · ×6 files · ×13 uses

```python
class DiskFiles
```

<a id="interface-rewrite_text"></a>

**`rewrite_text`** · `src/lib/host_files/disk_files.py:25-41` · function · ×2 files · ×3 uses

```python
def rewrite_text(path: Path, change: Callable[[str], str]) -> bool
```

Replace the UTF-8 text of *path* with what *change* makes of it, returning whether it differs.

- Line endings reach *change* as they are
- Blocks while a save of the same file runs, so never call it on the event loop
- Does not record the change
