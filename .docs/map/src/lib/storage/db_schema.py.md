# `src/lib/storage/db_schema.py`

Creates and upgrades the PostgreSQL schema by applying numbered SQL files, each exactly once.

Consumes:
- The SQL steps `db/schema/NNNN_*.sql`, in name order, or those of another checkout's folder
- `GIGACHAD_DATABASE_URL` when no URL is given

Provides:
- `upgrade`: applies all pending steps in one transaction or none, and returns their names
- Bringing a copy of a database to another folder's steps, or `SchemaMisfit` with the copy unchanged; previews use it to tell whether kept data fits a worktree
- `database_url` for the rest of the app

Invariants:
- An applied step file is never edited: its checksum is recorded and a difference raises `RuntimeError`; a schema change is a new numbered file

State:
- The table `applied_schema_steps` with each step's name and checksum

Facts:
- An advisory lock makes several workers starting at once upgrade one after the other
- A copy misfits when it applied a step that neither the folder nor the source database has with that checksum, or a pending step fails; a step only the source knows is accepted
- A folder without steps fits every copy, and a server failure (`psycopg.OperationalError`) is passed on, not reported as a misfit
- A new database runs the base `0057_schema.sql`; an older one that has `0057_workspace_review_rulings.sql` gets the base recorded without running it
- An older database lacking that step is refused unchanged and must first be upgraded with commit `85e6c5d183`
- The `python -m lib.storage.db_schema upgrade` command in that refusal belongs to the old commit: this file has no command line

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`perf/factory_export.py`](../../../perf/factory_export.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/content/references.py`](../content/references.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/previews/workspace_preview.py`](../previews/workspace_preview.py.md)
- [`src/lib/storage/postgres_pool.py`](postgres_pool.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`database_url`](#interface-database_url) | function | ×5 | ×5 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:55-62` |
| [`upgrade`](#interface-upgrade) | function | ×2 | ×2 | Apply all pending steps of *directory*, by default the app's own, or none; return their names. | `src/lib/storage/db_schema.py:108-130` |
| [`SchemaMisfit`](#interface-SchemaMisfit) | class | ×1 | ×1 | A database cannot go on with the schema steps of a folder. The message says why. | `src/lib/storage/db_schema.py:42-43` |
| [`bring_copy_to_steps`](#interface-bring_copy_to_steps) | function | ×1 | ×1 | Apply the pending steps of *directory* to a copy made of the database *source_url*, which is only read. | `src/lib/storage/db_schema.py:133-153` |
| [`APPLIED_TABLE`](#interface-APPLIED_TABLE) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:27` |
| [`BASE_STEP`](#interface-BASE_STEP) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:28` |
| [`LAST_REPLACED_STEP`](#interface-LAST_REPLACED_STEP) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:30` |
| [`LOCK_KEY`](#interface-LOCK_KEY) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:26` |
| [`REPLACED_STEPS_COMMIT`](#interface-REPLACED_STEPS_COMMIT) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:32` |
| [`SCHEMA_DIRECTORY`](#interface-SCHEMA_DIRECTORY) | constant | ×0 | ×0 |  | `src/lib/storage/db_schema.py:25` |
| [`SchemaStep`](#interface-SchemaStep) | class | ×0 | ×0 |  | `src/lib/storage/db_schema.py:36-39` |
| [`steps`](#interface-steps) | function | ×0 | ×0 | The schema steps in *directory*, in the order they apply. | `src/lib/storage/db_schema.py:46-52` |

<a id="interface-database_url"></a>

**`database_url`** · `src/lib/storage/db_schema.py:55-62` · function · ×5 files · ×5 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

<a id="interface-upgrade"></a>

**`upgrade`** · `src/lib/storage/db_schema.py:108-130` · function · ×2 files · ×2 uses

```python
def upgrade(url: str, directory: Path | None = None) -> list[str]
```

Apply all pending steps of *directory*, by default the app's own, or none; return their names.

RuntimeError when an applied one was edited, or the database misses steps the base replaced.

<a id="interface-SchemaMisfit"></a>

**`SchemaMisfit`** · `src/lib/storage/db_schema.py:42-43` · class · ×1 files · ×1 uses

```python
class SchemaMisfit(RuntimeError)
```

A database cannot go on with the schema steps of a folder. The message says why.

<a id="interface-bring_copy_to_steps"></a>

**`bring_copy_to_steps`** · `src/lib/storage/db_schema.py:133-153` · function · ×1 files · ×1 uses

```python
def bring_copy_to_steps(copy_url: str, source_url: str, directory: Path) -> None
```

Apply the pending steps of *directory* to a copy made of the database *source_url*, which is only read.

- `SchemaMisfit`, the copy unchanged, when it applied a step that neither *directory* nor the source has as it was
  then, or when a step does not apply
- `psycopg.OperationalError` when the server fails, which says nothing about the copy
- A folder without steps fits every copy

<a id="interface-APPLIED_TABLE"></a>

**`APPLIED_TABLE`** · `src/lib/storage/db_schema.py:27` · constant · ×0 files · ×0 uses

```python
APPLIED_TABLE
```

<a id="interface-BASE_STEP"></a>

**`BASE_STEP`** · `src/lib/storage/db_schema.py:28` · constant · ×0 files · ×0 uses

```python
BASE_STEP
```

<a id="interface-LAST_REPLACED_STEP"></a>

**`LAST_REPLACED_STEP`** · `src/lib/storage/db_schema.py:30` · constant · ×0 files · ×0 uses

```python
LAST_REPLACED_STEP
```

<a id="interface-LOCK_KEY"></a>

**`LOCK_KEY`** · `src/lib/storage/db_schema.py:26` · constant · ×0 files · ×0 uses

```python
LOCK_KEY
```

<a id="interface-REPLACED_STEPS_COMMIT"></a>

**`REPLACED_STEPS_COMMIT`** · `src/lib/storage/db_schema.py:32` · constant · ×0 files · ×0 uses

```python
REPLACED_STEPS_COMMIT
```

<a id="interface-SCHEMA_DIRECTORY"></a>

**`SCHEMA_DIRECTORY`** · `src/lib/storage/db_schema.py:25` · constant · ×0 files · ×0 uses

```python
SCHEMA_DIRECTORY
```

<a id="interface-SchemaStep"></a>

**`SchemaStep`** · `src/lib/storage/db_schema.py:36-39` · class · ×0 files · ×0 uses

```python
class SchemaStep
```

<a id="interface-steps"></a>

**`steps`** · `src/lib/storage/db_schema.py:46-52` · function · ×0 files · ×0 uses

```python
def steps(directory: Path) -> list[SchemaStep]
```

The schema steps in *directory*, in the order they apply.
