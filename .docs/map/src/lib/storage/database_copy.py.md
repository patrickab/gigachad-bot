# `src/lib/storage/database_copy.py`

Copies a PostgreSQL database under a new name on the same server, for previews that work on real data.

A live preview that works on real data gets a copy of the database. The dump is piped straight into the restore: no dump file is written and the source is only read. Chosen tables can be left empty.

Consumes:
- `pg_dump` and `pg_restore` on `PATH`, at least as new as the server
- A source login that may create and drop databases

Provides:
- A complete copy or an error fit for the user, replacing an earlier copy of that name
- Tables left empty together with every table that depends on their rows, so all foreign keys hold

Invariants:
- The password is passed in the environment only, never in arguments, and appears in no error
- Neither tool outlives the call, and a failure drops the partial database

Facts:
- A killed process cannot clean up: the partial database stays and the tools may go on filling it until `DROP DATABASE ... WITH (FORCE)`
- A copy refused before anything is created leaves an earlier copy in place
- The free-space check measures the disk of the app's state folder, which assumes the server runs on this host
- The parent must close its end of the pipe, else a dump whose restore died would block forever
- The copy starts from `template0` because additions to `template1` would collide with the dump

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/config.py`](../../config.py.md)

## Imported by

- [`src/lib/previews/workspace_preview.py`](../previews/workspace_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DatabaseCopyError`](#interface-DatabaseCopyError) | class | ×1 | ×1 | A database could not be copied. The message is fit for the user. | `src/lib/storage/database_copy.py:60-61` |
| [`copy_database`](#interface-copy_database) | function | ×1 | ×1 | Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name. | `src/lib/storage/database_copy.py:64-85` |
| [`CONNECT_TIMEOUT_SECONDS`](#interface-CONNECT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:27` |
| [`COPIED_SIZE`](#interface-COPIED_SIZE) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:53-57` |
| [`ERROR_TAIL_BYTES`](#interface-ERROR_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:30` |
| [`NAMED_TABLE`](#interface-NAMED_TABLE) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:32-37` |
| [`RESERVE_BYTES`](#interface-RESERVE_BYTES) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:29` |
| [`WITH_DEPENDENT_TABLES`](#interface-WITH_DEPENDENT_TABLES) | constant | ×0 | ×0 |  | `src/lib/storage/database_copy.py:39-52` |

<a id="interface-DatabaseCopyError"></a>

**`DatabaseCopyError`** · `src/lib/storage/database_copy.py:60-61` · class · ×1 files · ×1 uses

```python
class DatabaseCopyError(RuntimeError)
```

A database could not be copied. The message is fit for the user.

<a id="interface-copy_database"></a>

**`copy_database`** · `src/lib/storage/database_copy.py:64-85` · function · ×1 files · ×1 uses

```python
def copy_database(source_url: str, name: str, without_rows: Sequence[str] = ()) -> None
```

Make database *name* on the server of *source_url* with the source's schema and rows, replacing one of that name.

- *without_rows* names tables (`table` or `schema.table`) that stay empty in the copy, with every table that
  references one of them by foreign key, directly or through others
- Blocks until done. `DatabaseCopyError` leaves no database *name*, except when the copy is refused before
  anything is created (unknown table, too little free space, no connection): an earlier one then stays

<a id="interface-CONNECT_TIMEOUT_SECONDS"></a>

**`CONNECT_TIMEOUT_SECONDS`** · `src/lib/storage/database_copy.py:27` · constant · ×0 files · ×0 uses

```python
CONNECT_TIMEOUT_SECONDS
```

<a id="interface-COPIED_SIZE"></a>

**`COPIED_SIZE`** · `src/lib/storage/database_copy.py:53-57` · constant · ×0 files · ×0 uses

```python
COPIED_SIZE
```

<a id="interface-ERROR_TAIL_BYTES"></a>

**`ERROR_TAIL_BYTES`** · `src/lib/storage/database_copy.py:30` · constant · ×0 files · ×0 uses

```python
ERROR_TAIL_BYTES
```

<a id="interface-NAMED_TABLE"></a>

**`NAMED_TABLE`** · `src/lib/storage/database_copy.py:32-37` · constant · ×0 files · ×0 uses

```python
NAMED_TABLE
```

<a id="interface-RESERVE_BYTES"></a>

**`RESERVE_BYTES`** · `src/lib/storage/database_copy.py:29` · constant · ×0 files · ×0 uses

```python
RESERVE_BYTES
```

<a id="interface-WITH_DEPENDENT_TABLES"></a>

**`WITH_DEPENDENT_TABLES`** · `src/lib/storage/database_copy.py:39-52` · constant · ×0 files · ×0 uses

```python
WITH_DEPENDENT_TABLES
```
