# `src/lib/foundation/atomic_write.py`

Replaces a file on disk in one step, so readers never see half-written content.

The content goes to a temporary file beside the target, which is then renamed over it. Mounted files, a linked repository's architecture files, Jupyter, previews, Pi model settings and mirrored assets are written this way.

Consumes:
- A target directory that already exists

Provides:
- All-or-nothing replacement, with an optional last check right before the rename that calls it off

Invariants:
- The temporary file lies in the target's directory under a name unique per write, so concurrent writers never share it
- The temporary file never outlives the call, unless the process is killed during it
- With a mode given, the file is never more widely readable than that, not even before the rename: the content may be a secret

Facts:
- A return value of False means the last check called the write off, not that it failed
- Without a mode the file gets the umask default, not the replaced file's permissions
- The target's name is left out of the temporary name, because a long one would exceed the file system's limit
- Nothing is synced to disk: the guarantee covers concurrent readers, not a power loss

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`perf/factory_export.py`](../../../perf/factory_export.py.md)
- [`src/lib/content/architecture_workspace.py`](../content/architecture_workspace.py.md)
- [`src/lib/host_files/disk_files.py`](../host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)
- [`src/lib/host_programs/jupyter.py`](../host_programs/jupyter.py.md)
- [`src/lib/machine_sync/login_sync.py`](../machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/machines.py`](../machine_sync/machines.py.md)
- [`src/lib/model_access/pi_models_json.py`](../model_access/pi_models_json.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`write_atomically`](#interface-write_atomically) | function | ×10 | ×10 | Replace *path*, whose directory must exist, with *content*; False when *unless* holds right before that. | `src/lib/foundation/atomic_write.py:16-38` |

<a id="interface-write_atomically"></a>

**`write_atomically`** · `src/lib/foundation/atomic_write.py:16-38` · function · ×10 files · ×10 uses

```python
def write_atomically(
    path: Path, content: bytes, *, mode: int | None = None, unless: Callable[[], bool] | None = None
) -> bool
```

Replace *path*, whose directory must exist, with *content*; False when *unless* holds right before that.

*mode* sets the permission bits exactly, regardless of the umask. Without it they are those of a plain `open`.
