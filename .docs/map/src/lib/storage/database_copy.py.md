# `src/lib/storage/database_copy.py`

Copies a PostgreSQL database under a new name on the same server, for previews that work on real data.

A live preview that works on real data gets a copy of the database. The dump is piped straight into the restore: no dump file is written and the source is only read. Chosen tables can be left empty.

Consumes:
- `pg_dump` and `pg_restore` on `PATH`, at least as new as the server
- A source login that may create and drop databases

Provides:
- A copy or an error fit for the user, replacing an earlier copy of that name
- A distinct error for too little disk space, raised before anything is touched, so the caller can free space and retry
- The free space of the disk that holds the databases
- Tables left empty together with every table that depends on their rows, so all foreign keys hold

Invariants:
- The password is passed in the environment only, never in arguments, and appears in no error
- Neither tool outlives the call, and a failure drops the partial database

Facts:
- A killed process cannot clean up: the partial database stays and the tools may go on filling it until `DROP DATABASE ... WITH (FORCE)`
- A copy refused before anything is created leaves an earlier copy in place
- The restore runs with `synchronous_commit=off` for speed, so a server crash just after a copy can lose its end; its `PGOPTIONS` replaces one from the caller's environment
- The free-space check measures the disk of the app's state folder, which assumes the server runs on this host
- The parent must close its end of the pipe, else a dump whose restore died would block forever
- The copy starts from `template0` because additions to `template1` would collide with the dump

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/lib/previews/preview_cleanup.py`](../previews/preview_cleanup.py.md)
- [`src/lib/previews/workspace_preview.py`](../previews/workspace_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DatabaseCopyError`](#interface-DatabaseCopyError) | class | ×1 | ×1 | A database could not be copied. The message is fit for the user and holds no password. | `src/lib/storage/database_copy.py:56-57` |
| [`NotEnoughSpaceError`](#interface-NotEnoughSpaceError) | class | ×1 | ×1 | The disk has no room for the copy. Nothing was touched, so it can be tried again once there is. | `src/lib/storage/database_copy.py:60-61` |
| [`RESERVE_BYTES`](#interface-RESERVE_BYTES) | constant | ×1 | ×1 |  | `src/lib/storage/database_copy.py:22` |
| [`copy_database`](#interface-copy_database) | function | ×1 | ×1 | Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name. | `src/lib/storage/database_copy.py:64-85` |
| [`free_disk_bytes`](#interface-free_disk_bytes) | function | ×1 | ×1 | The free space of the disk that holds the databases. | `src/lib/storage/database_copy.py:120-125` |
| [`CONNECT_TIMEOUT_SECONDS`](#interface-CONNECT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:20` |
| [`COPIED_SIZE`](#interface-COPIED_SIZE) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:49-53` |
| [`ERROR_TAIL_BYTES`](#interface-ERROR_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:23` |
| [`NAMED_TABLE`](#interface-NAMED_TABLE) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:28-33` |
| [`RESTORE_SERVER_OPTIONS`](#interface-RESTORE_SERVER_OPTIONS) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:26` |
| [`WITH_DEPENDENT_TABLES`](#interface-WITH_DEPENDENT_TABLES) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:35-48` |

<a id="interface-DatabaseCopyError"></a>

**`DatabaseCopyError`** · `src/lib/storage/database_copy.py:56-57` · class · ×1 files · ×1 uses

```python
class DatabaseCopyError(RuntimeError)
```

A database could not be copied. The message is fit for the user and holds no password.

<a id="interface-NotEnoughSpaceError"></a>

**`NotEnoughSpaceError`** · `src/lib/storage/database_copy.py:60-61` · class · ×1 files · ×1 uses

```python
class NotEnoughSpaceError(DatabaseCopyError)
```

The disk has no room for the copy. Nothing was touched, so it can be tried again once there is.

<a id="interface-RESERVE_BYTES"></a>

**`RESERVE_BYTES`** · `src/lib/storage/database_copy.py:22` · constant · ×1 files · ×1 uses

```python
RESERVE_BYTES
```

<a id="interface-copy_database"></a>

**`copy_database`** · `src/lib/storage/database_copy.py:64-85` · function · ×1 files · ×1 uses

```python
def copy_database(source_url: str, name: str, without_rows: Sequence[str] = ()) -> None
```

Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name.

- *without_rows* names tables (`table` or `schema.table`) that stay empty, as does every table whose foreign keys
  lead to one of them
- A failed copy leaves no database *name*. One refused before it starts leaves an earlier one as it was
- A process killed meanwhile leaves a partial database, which the tools may go on filling

<a id="interface-free_disk_bytes"></a>

**`free_disk_bytes`** · `src/lib/storage/database_copy.py:120-125` · function · ×1 files · ×1 uses

```python
def free_disk_bytes() -> int
```

The free space of the disk that holds the databases.

<a id="interface-CONNECT_TIMEOUT_SECONDS"></a>

**`CONNECT_TIMEOUT_SECONDS`** · `src/lib/storage/database_copy.py:20` · constant · ×0 files · ×0 uses

```python
CONNECT_TIMEOUT_SECONDS
```

<a id="interface-COPIED_SIZE"></a>

**`COPIED_SIZE`** · `src/lib/storage/database_copy.py:49-53` · constant · ×0 files · ×0 uses

```python
COPIED_SIZE
```

<a id="interface-ERROR_TAIL_BYTES"></a>

**`ERROR_TAIL_BYTES`** · `src/lib/storage/database_copy.py:23` · constant · ×0 files · ×0 uses

```python
ERROR_TAIL_BYTES
```

<a id="interface-NAMED_TABLE"></a>

**`NAMED_TABLE`** · `src/lib/storage/database_copy.py:28-33` · constant · ×0 files · ×0 uses

```python
NAMED_TABLE
```

<a id="interface-RESTORE_SERVER_OPTIONS"></a>

**`RESTORE_SERVER_OPTIONS`** · `src/lib/storage/database_copy.py:26` · constant · ×0 files · ×0 uses

```python
RESTORE_SERVER_OPTIONS
```

<a id="interface-WITH_DEPENDENT_TABLES"></a>

**`WITH_DEPENDENT_TABLES`** · `src/lib/storage/database_copy.py:35-48` · constant · ×0 files · ×0 uses

```python
WITH_DEPENDENT_TABLES
```
