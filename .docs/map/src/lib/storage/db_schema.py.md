# `src/lib/storage/db_schema.py`

Apply checksum-protected PostgreSQL schema steps.

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`perf/factory_export.py`](../../../perf/factory_export.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/storage/postgres_pool.py`](postgres_pool.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`database_url`](#interface-database_url) | function | ×5 | ×5 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:48-55` |
| [`upgrade`](#interface-upgrade) | function | ×2 | ×2 | Apply all pending steps or none, return their names. | `src/lib/storage/db_schema.py:101-123` |
| [`APPLIED_TABLE`](#interface-APPLIED_TABLE) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:24` |
| [`BASE_STEP`](#interface-BASE_STEP) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:25` |
| [`LAST_REPLACED_STEP`](#interface-LAST_REPLACED_STEP) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:27` |
| [`LOCK_KEY`](#interface-LOCK_KEY) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:23` |
| [`REPLACED_STEPS_COMMIT`](#interface-REPLACED_STEPS_COMMIT) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:29` |
| [`SCHEMA_DIRECTORY`](#interface-SCHEMA_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:22` |
| [`SchemaStep`](#interface-SchemaStep) | class | ×0 | ×0 |  | `src/lib/storage/db_schema.py:33-36` |
| [`steps`](#interface-steps) | function | ×0 | ×0 | The schema steps shipped with the app, in the order they apply. | `src/lib/storage/db_schema.py:39-45` |

<a id="interface-database_url"></a>

**`database_url`** · `src/lib/storage/db_schema.py:48-55` · function · ×5 files · ×5 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

<a id="interface-upgrade"></a>

**`upgrade`** · `src/lib/storage/db_schema.py:101-123` · function · ×2 files · ×2 uses

```python
def upgrade(url: str) -> list[str]
```

Apply all pending steps or none, return their names.

RuntimeError when an applied one was edited, or the database misses steps the base replaced.

<a id="interface-APPLIED_TABLE"></a>

**`APPLIED_TABLE`** · `src/lib/storage/db_schema.py:24` · constant · ×0 files · ×0 uses

```python
APPLIED_TABLE
```

<a id="interface-BASE_STEP"></a>

**`BASE_STEP`** · `src/lib/storage/db_schema.py:25` · constant · ×0 files · ×0 uses

```python
BASE_STEP
```

<a id="interface-LAST_REPLACED_STEP"></a>

**`LAST_REPLACED_STEP`** · `src/lib/storage/db_schema.py:27` · constant · ×0 files · ×0 uses

```python
LAST_REPLACED_STEP
```

<a id="interface-LOCK_KEY"></a>

**`LOCK_KEY`** · `src/lib/storage/db_schema.py:23` · constant · ×0 files · ×0 uses

```python
LOCK_KEY
```

<a id="interface-REPLACED_STEPS_COMMIT"></a>

**`REPLACED_STEPS_COMMIT`** · `src/lib/storage/db_schema.py:29` · constant · ×0 files · ×0 uses

```python
REPLACED_STEPS_COMMIT
```

<a id="interface-SCHEMA_DIRECTORY"></a>

**`SCHEMA_DIRECTORY`** · `src/lib/storage/db_schema.py:22` · constant · ×0 files · ×0 uses

```python
SCHEMA_DIRECTORY
```

<a id="interface-SchemaStep"></a>

**`SchemaStep`** · `src/lib/storage/db_schema.py:33-36` · class · ×0 files · ×0 uses

```python
class SchemaStep
```

<a id="interface-steps"></a>

**`steps`** · `src/lib/storage/db_schema.py:39-45` · function · ×0 files · ×0 uses

```python
def steps() -> list[SchemaStep]
```

The schema steps shipped with the app, in the order they apply.
