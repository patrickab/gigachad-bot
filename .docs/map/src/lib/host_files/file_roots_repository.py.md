# `src/lib/host_files/file_roots_repository.py`

Stores which folders a user has mounted and which they unmounted, as database rows per user.

Keeps only paths; the files in those folders never pass through here. The storage sits behind a small interface, so the file access code does not depend on the database. Unmounted folders are remembered so that listing agent threads does not mount their repositories again.

Consumes:
- The `vault_roots` (mounted) and `removed_mounts` (unmounted by the user) tables through a user scope that supplies the connection and the user id

Provides:
- The user's root paths in registration order
- Mounting by hand, which also forgets an earlier removal
- Mounting in bulk that skips folders the user unmounted and answers only the rows it inserted
- Removal of every stored spelling of a folder, remembered only when a row was deleted

Invariants:
- Row changes and their `vault_root` change records commit in one transaction
- A write touches only the folders it names: requests overlap, so a list read earlier must not decide about other folders

Facts:
- Paths in `vault_roots` can be in any spelling and must be resolved again on load, because rows can come from another host; the caller finds the spellings to remove
- `removed_mounts` holds resolved paths and is matched by exact text, so callers pass resolved folders

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/storage/changes.py`](../storage/changes.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/host_files/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresFileRootRepository`](#interface-PostgresFileRootRepository) | class | ×2 | ×2 | The registry is ``vault_roots`` rows for one authenticated user. | `src/lib/host_files/file_roots_repository.py:41-99` |
| [`FileRootRepository`](#interface-FileRootRepository) | class | ×1 | ×1 | Where the *root registry* lives. File root file contents never pass through here. | `src/lib/host_files/file_roots_repository.py:25-38` |
| [`all_mounted_folders`](#interface-all_mounted_folders) | function | ×1 | ×1 | The mounted folders of every user, as registered: `~` may stand for the home directory. | `src/lib/host_files/file_roots_repository.py:18-22` |

<a id="interface-PostgresFileRootRepository"></a>

**`PostgresFileRootRepository`** · `src/lib/host_files/file_roots_repository.py:41-99` · class · ×2 files · ×2 uses

```python
class PostgresFileRootRepository
```

The registry is ``vault_roots`` rows for one authenticated user.

Stored paths are whatever spelling the caller registered; ``FileRoots``
re-resolves them on load, so a row migrated from another host is resolved
against *this* host's filesystem.

<a id="interface-FileRootRepository"></a>

**`FileRootRepository`** · `src/lib/host_files/file_roots_repository.py:25-38` · class · ×1 files · ×1 uses

```python
class FileRootRepository(Protocol)
```

Where the *root registry* lives. File root file contents never pass through here.

<a id="interface-all_mounted_folders"></a>

**`all_mounted_folders`** · `src/lib/host_files/file_roots_repository.py:18-22` · function · ×1 files · ×1 uses

```python
def all_mounted_folders(pool: ConnectionPool) -> list[str]
```

The mounted folders of every user, as registered: `~` may stand for the home directory.
