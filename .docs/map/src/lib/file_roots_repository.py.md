# `src/lib/file_roots_repository.py`

Stores which folders a user has mounted, as database rows per user.

Keeps only the list of paths; the files in those folders never pass through here. The storage sits behind a small interface, so the file access code does not depend on the database.

Consumes:
- The `vault_roots` table through a user scope that supplies the connection and the user id

Provides:
- The user's root paths in registration order
- A whole-list replace that writes only the differences and records each as a change event of kind `vault_root`

Invariants:
- Row changes and their change records commit in one transaction

Facts:
- Paths are stored in the spelling given and must be resolved again on load, because rows can come from another host
- Saving replaces the whole list: a root another writer added since the load is deleted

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
