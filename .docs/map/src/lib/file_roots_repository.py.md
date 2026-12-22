# `src/lib/file_roots_repository.py`

Stores a user's file root list as vault_roots rows.

Whole-registry replace per user; paths as the caller registered them.

Consumes:
- vault_roots table

Provides:
- FileRootRepository protocol, PostgresFileRootRepository

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/changes.py`](changes.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRootRepository`](#interface-FileRootRepository) | class | ×1 | ×1 | Where the *root registry* lives. File root file contents never pass through here. | `src/lib/file_roots_repository.py:11-18` |
| [`PostgresFileRootRepository`](#interface-PostgresFileRootRepository) | class | ×1 | ×1 | The registry is ``vault_roots`` rows for one authenticated user. | `src/lib/file_roots_repository.py:21-57` |

<a id="interface-FileRootRepository"></a>

**`FileRootRepository`** · `src/lib/file_roots_repository.py:11-18` · class · ×1 files · ×1 uses

```python
class FileRootRepository(Protocol)
```

Where the *root registry* lives. File root file contents never pass through here.

<a id="interface-PostgresFileRootRepository"></a>

**`PostgresFileRootRepository`** · `src/lib/file_roots_repository.py:21-57` · class · ×1 files · ×1 uses

```python
class PostgresFileRootRepository
```

The registry is ``vault_roots`` rows for one authenticated user.

Stored paths are whatever spelling the caller registered; ``FileRoots``
re-resolves them on load, so a row migrated from another host is resolved
against *this* host's filesystem.
