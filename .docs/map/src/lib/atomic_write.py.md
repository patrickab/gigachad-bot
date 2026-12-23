# `src/lib/atomic_write.py`

Replace a file in one rename, so a reader sees the old content or the whole new one, never half a file.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/architecture_workspace.py`](architecture_workspace.py.md)
- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/jupyter.py`](jupyter.py.md)
- [`src/lib/learnharness_config.py`](learnharness_config.py.md)
- [`src/lib/pi_models_json.py`](pi_models_json.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`write_atomically`](#interface-write_atomically) | function | ×6 | ×6 | Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename. | `src/lib/atomic_write.py:22-44` |

<a id="interface-write_atomically"></a>

**`write_atomically`** · `src/lib/atomic_write.py:22-44` · function · ×6 files · ×6 uses

```python
def write_atomically(
    path: Path, content: bytes, *, mode: int | None = None, unless: Callable[[], bool] | None = None
) -> bool
```

Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename.

*path*'s directory must exist. *mode* sets the file's permission bits exactly, regardless of the umask.
