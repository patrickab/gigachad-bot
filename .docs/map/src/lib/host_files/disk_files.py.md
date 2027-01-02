# `src/lib/host_files/disk_files.py`

Writes files in the mounted folders and records each change so the user's other devices learn of it.

Consumes:
- The file roots, which confine creating and writing to the mounted folders
- The user scope's change record, the file lock, atomic writes and text merging

Provides:
- Create, write and merge-on-save (`write_over`, which writes nothing on `TextMergeConflict`), each recorded
- Merge-on-save does not bring back a deleted file: without the file an empty base creates it, any other raises `FileGoneError`
- Recording of writes and removals done elsewhere
- `rewrite_text`: a locked, atomic in-place rewrite that keeps the file's mode and records nothing

Facts:
- `write_over` and `rewrite_text` take a per-file lock and block, so never call them on the event loop; `write` and `create` take no lock here
- `rewrite_text` opens the file for writing first, so a write-protected file is refused instead of replaced by the rename
- `rewrite_text` writes to the resolved target and hands line endings to the change unchanged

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
| [`DiskFiles`](#interface-DiskFiles) | class | ×6 | ×13 |  | `src/lib/host_files/disk_files.py:48-93` |
| [`rewrite_text`](#interface-rewrite_text) | function | ×2 | ×3 | Replace the UTF-8 text of *path* with what *change* makes of it, returning whether it differs. | `src/lib/host_files/disk_files.py:29-45` |
| [`FileGoneError`](#interface-FileGoneError) | class | ×1 | ×1 | The file a text was made from is not there any more. | `src/lib/host_files/disk_files.py:21-22` |

<a id="interface-DiskFiles"></a>

**`DiskFiles`** · `src/lib/host_files/disk_files.py:48-93` · class · ×6 files · ×13 uses

```python
class DiskFiles
```

<a id="interface-rewrite_text"></a>

**`rewrite_text`** · `src/lib/host_files/disk_files.py:29-45` · function · ×2 files · ×3 uses

```python
def rewrite_text(path: Path, change: Callable[[str], str]) -> bool
```

Replace the UTF-8 text of *path* with what *change* makes of it, returning whether it differs.

- Line endings reach *change* as they are
- Blocks while a save of the same file runs, so never call it on the event loop
- Does not record the change

<a id="interface-FileGoneError"></a>

**`FileGoneError`** · `src/lib/host_files/disk_files.py:21-22` · class · ×1 files · ×1 uses

```python
class FileGoneError(Exception)
```

The file a text was made from is not there any more.
