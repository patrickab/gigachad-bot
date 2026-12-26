# `src/lib/db_schema.py`

Brings the PostgreSQL schema up to date by applying the numbered SQL files in `db/schema`.
Entry: Command line for the database schema: `status` and `upgrade`

Each SQL file is one forward step, applied once and then frozen. The database records a checksum per applied file, so a later edit is refused instead of silently differing from the live schema.

Consumes:
- Files named `NNNN_*.sql` in `db/schema`, applied in name order
- `GIGACHAD_DATABASE_URL`, unless a URL is passed

Provides:
- An upgrade that applies all pending steps or none
- A list of applied and pending steps

Invariants:
- A schema change is always a new numbered file, never an edit of an applied one
- Concurrent upgrades wait for each other on an advisory lock

State:
- The `applied_schema_steps` table: name, checksum and time per applied step

Facts:
- All pending steps run in one transaction, so a statement PostgreSQL refuses inside a transaction cannot be a step
- Even the status command writes: it creates the bookkeeping table when missing
- An old `schema_migrations` table, back after restoring an older dump, is renamed so its steps are not replayed

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../scripts/compact_stored_data.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/postgres_pool.py`](postgres_pool.py.md)
- [`src/lib/preview_runtime.py`](preview_runtime.py.md)
- [`src/lib/references.py`](references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`database_url`](#interface-database_url) | function | ×5 | ×6 | Return an explicit URL or the required runtime configuration value. | `src/lib/db_schema.py:40-47` |
| [`upgrade`](#interface-upgrade) | function | ×1 | ×1 | Apply each unapplied step in a single transaction. | `src/lib/db_schema.py:85-104` |
| [`APPLIED_TABLE`](#interface-APPLIED_TABLE) | constant | ×0 | ×0 |  | `src/lib/db_schema.py:21` |
| [`LOCK_KEY`](#interface-LOCK_KEY) | constant | ×0 | ×0 |  | `src/lib/db_schema.py:20` |
| [`SCHEMA_DIRECTORY`](#interface-SCHEMA_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/db_schema.py:19` |
| [`SchemaStep`](#interface-SchemaStep) | class | ×0 | ×0 |  | `src/lib/db_schema.py:25-28` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `src/lib/db_schema.py:107-120` |
| [`status`](#interface-status) | function | ×0 | ×0 | Return every shipped step and whether the database has applied it. | `src/lib/db_schema.py:71-82` |
| [`steps`](#interface-steps) | function | ×0 | ×0 | Load the ordered schema steps shipped with the application. | `src/lib/db_schema.py:31-37` |

<a id="interface-database_url"></a>

**`database_url`** · `src/lib/db_schema.py:40-47` · function · ×5 files · ×6 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

Return an explicit URL or the required runtime configuration value.

<a id="interface-upgrade"></a>

**`upgrade`** · `src/lib/db_schema.py:85-104` · function · ×1 files · ×1 uses

```python
def upgrade(url: str) -> list[str]
```

Apply each unapplied step in a single transaction.

<a id="interface-APPLIED_TABLE"></a>

**`APPLIED_TABLE`** · `src/lib/db_schema.py:21` · constant · ×0 files · ×0 uses

```python
APPLIED_TABLE
```

<a id="interface-LOCK_KEY"></a>

**`LOCK_KEY`** · `src/lib/db_schema.py:20` · constant · ×0 files · ×0 uses

```python
LOCK_KEY
```

<a id="interface-SCHEMA_DIRECTORY"></a>

**`SCHEMA_DIRECTORY`** · `src/lib/db_schema.py:19` · constant · ×0 files · ×0 uses

```python
SCHEMA_DIRECTORY
```

<a id="interface-SchemaStep"></a>

**`SchemaStep`** · `src/lib/db_schema.py:25-28` · class · ×0 files · ×0 uses

```python
class SchemaStep
```

<a id="interface-main"></a>

**`main`** · `src/lib/db_schema.py:107-120` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-status"></a>

**`status`** · `src/lib/db_schema.py:71-82` · function · ×0 files · ×0 uses

```python
def status(url: str) -> list[tuple[SchemaStep, bool]]
```

Return every shipped step and whether the database has applied it.

<a id="interface-steps"></a>

**`steps`** · `src/lib/db_schema.py:31-37` · function · ×0 files · ×0 uses

```python
def steps() -> list[SchemaStep]
```

Load the ordered schema steps shipped with the application.
