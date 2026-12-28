# `src/lib/storage/db_schema.py`

Apply checksum-protected PostgreSQL schema steps.

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`perf/factory_export.py`](../../../perf/factory_export.py.md)
- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/storage/postgres_pool.py`](postgres_pool.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`database_url`](#interface-database_url) | function | ×6 | ×6 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:40-47` |
| [`upgrade`](#interface-upgrade) | function | ×2 | ×2 | Apply all pending steps or none, return their names. RuntimeError when an applied one was edited. | `src/lib/storage/db_schema.py:84-103` |
| [`APPLIED_TABLE`](#interface-APPLIED_TABLE) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:21` |
| [`LOCK_KEY`](#interface-LOCK_KEY) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:20` |
| [`SCHEMA_DIRECTORY`](#interface-SCHEMA_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:19` |
| [`SchemaStep`](#interface-SchemaStep) | class | ×0 | ×0 |  | `src/lib/storage/db_schema.py:25-28` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `src/lib/storage/db_schema.py:106-119` |
| [`status`](#interface-status) | function | ×0 | ×0 | Every shipped step and whether the database has applied it. RuntimeError when an applied one was edited. | `src/lib/storage/db_schema.py:70-81` |
| [`steps`](#interface-steps) | function | ×0 | ×0 | The schema steps shipped with the app, in the order they apply. | `src/lib/storage/db_schema.py:31-37` |

<a id="interface-database_url"></a>

**`database_url`** · `src/lib/storage/db_schema.py:40-47` · function · ×6 files · ×6 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

<a id="interface-upgrade"></a>

**`upgrade`** · `src/lib/storage/db_schema.py:84-103` · function · ×2 files · ×2 uses

```python
def upgrade(url: str) -> list[str]
```

Apply all pending steps or none, return their names. RuntimeError when an applied one was edited.

<a id="interface-APPLIED_TABLE"></a>

**`APPLIED_TABLE`** · `src/lib/storage/db_schema.py:21` · constant · ×0 files · ×0 uses

```python
APPLIED_TABLE
```

<a id="interface-LOCK_KEY"></a>

**`LOCK_KEY`** · `src/lib/storage/db_schema.py:20` · constant · ×0 files · ×0 uses

```python
LOCK_KEY
```

<a id="interface-SCHEMA_DIRECTORY"></a>

**`SCHEMA_DIRECTORY`** · `src/lib/storage/db_schema.py:19` · constant · ×0 files · ×0 uses

```python
SCHEMA_DIRECTORY
```

<a id="interface-SchemaStep"></a>

**`SchemaStep`** · `src/lib/storage/db_schema.py:25-28` · class · ×0 files · ×0 uses

```python
class SchemaStep
```

<a id="interface-main"></a>

**`main`** · `src/lib/storage/db_schema.py:106-119` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-status"></a>

**`status`** · `src/lib/storage/db_schema.py:70-81` · function · ×0 files · ×0 uses

```python
def status(url: str) -> list[tuple[SchemaStep, bool]]
```

Every shipped step and whether the database has applied it. RuntimeError when an applied one was edited.

<a id="interface-steps"></a>

**`steps`** · `src/lib/storage/db_schema.py:31-37` · function · ×0 files · ×0 uses

```python
def steps() -> list[SchemaStep]
```

The schema steps shipped with the app, in the order they apply.
