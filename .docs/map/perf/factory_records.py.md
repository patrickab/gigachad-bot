# `perf/factory_records.py`

Stores records of the agent factory for good in Parquet tables, and reads them back as polars frames.

It declares the tables of waves, tasks, agents, reviews, gate runs and messages and owns how any table is written and read. The export command writes them and analysis of the factory reads them.

Consumes:
- `GIGACHAD_FACTORY_RECORDS_DIR`, else `factory-records` in the app's state folder
- The units, names and nesting of the factory's `FiguresExport` answer (packages/agent-factory/src/answers.ts)

Provides:
- Upsert by key that is atomic per file, also under concurrent writers
- Scans that give every declared column, null where never stored
- The size and weekly growth of every table on disk

Invariants:
- A schema may only grow by new columns and struct fields; any other change, also of the key, needs a migration
- In a table split by day, the `at` of a stored key never changes, and an upsert is all or nothing per day only
- Tables with prompts, code or answers lie in `texts/`, apart from `figures/`; the folders are private to the user
- Serving processes must not import it: polars costs memory and start time

Facts:
- An upsert replaces the whole row of a key: an older checkout keeps newer columns of other rows but loses them on rows it rewrites
- Upsert reads the stored file directly, not through `scan`, so newer columns are not dropped
- A table file is read whole into memory before scanning, so a concurrent replace cannot split a query

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/compact.py`](compact.py.md)
- [`perf/recorder.py`](recorder.py.md)

## Imported by

- [`perf/factory_export.py`](factory_export.py.md)
- [`perf/review_records.py`](review_records.py.md)
- [`perf/tool_calls.py`](tool_calls.py.md)
- [`skills/analyze-factory/frames.py`](../skills/analyze-factory/frames.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scan`](#interface-scan) | function | ×4 | ×20 | Read all rows ever stored, one per key; a column or struct field never stored is null. | `perf/factory_records.py:335-347` |
| [`REVIEWS`](#interface-REVIEWS) | constant | ×3 | ×6 |  | `perf/factory_records.py:255-285` |
| [`Table`](#interface-Table) | class | ×3 | ×10 | A kind of record. | `perf/factory_records.py:51-89` |
| [`AGENTS`](#interface-AGENTS) | constant | ×2 | ×7 |  | `perf/factory_records.py:230-254` |
| [`GATES`](#interface-GATES) | constant | ×2 | ×3 |  | `perf/factory_records.py:286-309` |
| [`MESSAGES`](#interface-MESSAGES) | constant | ×2 | ×4 |  | `perf/factory_records.py:310-332` |
| [`TASKS`](#interface-TASKS) | constant | ×2 | ×4 |  | `perf/factory_records.py:206-229` |
| [`WAVES`](#interface-WAVES) | constant | ×2 | ×5 |  | `perf/factory_records.py:173-205` |
| [`root_dir`](#interface-root_dir) | function | ×2 | ×4 | Return the folder all records and their export's state lie in. | `perf/factory_records.py:382-386` |
| [`upsert`](#interface-upsert) | function | ×2 | ×2 | Store `rows`, each replacing the stored row of its key as a whole, in one step for readers and after a crash. | `perf/factory_records.py:350-367` |
| [`TIME`](#interface-TIME) | constant | ×1 | ×2 |  | `perf/factory_records.py:92` |
| [`CODER_FIGURES`](#interface-CODER_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:146-154` |
| [`CODER_FLOW`](#interface-CODER_FLOW) | constant | ×0 | ×0 |  | `perf/factory_records.py:97-99` |
| [`CODER_TIME`](#interface-CODER_TIME) | constant | ×0 | ×0 |  | `perf/factory_records.py:136-145` |
| [`COMMON_COLUMNS`](#interface-COMMON_COLUMNS) | constant | ×0 | ×0 |  | `perf/factory_records.py:29-35` |
| [`DIRECTORY_VARIABLE`](#interface-DIRECTORY_VARIABLE) | constant | ×0 | ×0 |  | `perf/factory_records.py:27` |
| [`DISCARDED`](#interface-DISCARDED) | constant | ×0 | ×0 |  | `perf/factory_records.py:123` |
| [`FLOW`](#interface-FLOW) | constant | ×0 | ×0 |  | `perf/factory_records.py:108` |
| [`GROWTH_WEEKS`](#interface-GROWTH_WEEKS) | constant | ×0 | ×0 |  | `perf/factory_records.py:47` |
| [`LONGEST_CHAIN`](#interface-LONGEST_CHAIN) | constant | ×0 | ×0 |  | `perf/factory_records.py:100-107` |
| [`ORCHESTRATOR_FIGURES`](#interface-ORCHESTRATOR_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:155-162` |
| [`REVIEWER_FIGURES`](#interface-REVIEWER_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:163-170` |
| [`RUNTIME_PARTS`](#interface-RUNTIME_PARTS) | constant | ×0 | ×0 |  | `perf/factory_records.py:96` |
| [`SCOUT_FIGURES`](#interface-SCOUT_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:171` |
| [`SESSION_FIGURES`](#interface-SESSION_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:124-135` |
| [`SEVERITY_COUNTS`](#interface-SEVERITY_COUNTS) | constant | ×0 | ×0 |  | `perf/factory_records.py:94` |
| [`SIZES_SCHEMA`](#interface-SIZES_SCHEMA) | constant | ×0 | ×0 |  | `perf/factory_records.py:36-46` |
| [`TABLE_NAME_PATTERN`](#interface-TABLE_NAME_PATTERN) | constant | ×0 | ×0 |  | `perf/factory_records.py:28` |
| [`TASK_ROUNDS`](#interface-TASK_ROUNDS) | constant | ×0 | ×0 |  | `perf/factory_records.py:109-122` |
| [`WAKE_UPS`](#interface-WAKE_UPS) | constant | ×0 | ×0 |  | `perf/factory_records.py:95` |
| [`sizes`](#interface-sizes) | function | ×0 | ×0 | Describe every table found on disk, by name; `bytes_per_week` is null for one younger than `GROWTH_WEEKS`. | `perf/factory_records.py:370-379` |

<a id="interface-scan"></a>

**`scan`** · `perf/factory_records.py:335-347` · function · ×4 files · ×20 uses

```python
def scan(table: Table) -> pl.LazyFrame
```

Read all rows ever stored, one per key; a column or struct field never stored is null.

The rows are those stored now; of a table split by day, those stored when the query runs.

<a id="interface-REVIEWS"></a>

**`REVIEWS`** · `perf/factory_records.py:255-285` · constant · ×3 files · ×6 uses

```python
REVIEWS
```

<a id="interface-Table"></a>

**`Table`** · `perf/factory_records.py:51-89` · class · ×3 files · ×10 uses

```python
class Table
```

A kind of record.

Attributes
----------
name : str
    Lower case letters and underscores, unique over all tables.
schema : pl.Schema
    The columns of its rows without `COMMON_COLUMNS`. It may grow by new columns and struct fields; any other
    change, also of `key`, needs a migration of the stored file.
key : tuple[str, ...]
    The columns that identify a row.
holds_text : bool
    True -> may hold prompts, code or answers, kept in a folder apart
    False -> ids, tags, numbers, times and flags only
is_split_by_day : bool
    True -> rows are stored apart per UTC day of `at`, for a table too large to rewrite whole. The `at` of a stored
    key must never change, and an `upsert` is all or nothing per day only
    False -> one file, an `upsert` is all or nothing

<a id="interface-AGENTS"></a>

**`AGENTS`** · `perf/factory_records.py:230-254` · constant · ×2 files · ×7 uses

```python
AGENTS
```

<a id="interface-GATES"></a>

**`GATES`** · `perf/factory_records.py:286-309` · constant · ×2 files · ×3 uses

```python
GATES
```

<a id="interface-MESSAGES"></a>

**`MESSAGES`** · `perf/factory_records.py:310-332` · constant · ×2 files · ×4 uses

```python
MESSAGES
```

<a id="interface-TASKS"></a>

**`TASKS`** · `perf/factory_records.py:206-229` · constant · ×2 files · ×4 uses

```python
TASKS
```

<a id="interface-WAVES"></a>

**`WAVES`** · `perf/factory_records.py:173-205` · constant · ×2 files · ×5 uses

```python
WAVES
```

<a id="interface-root_dir"></a>

**`root_dir`** · `perf/factory_records.py:382-386` · function · ×2 files · ×4 uses

```python
def root_dir() -> Path
```

Return the folder all records and their export's state lie in.

<a id="interface-upsert"></a>

**`upsert`** · `perf/factory_records.py:350-367` · function · ×2 files · ×2 uses

```python
def upsert(table: Table, rows: pl.DataFrame) -> None
```

Store `rows`, each replacing the stored row of its key as a whole, in one step for readers and after a crash.

Raises ValueError and stores nothing when `rows` do not fit the table or the stored rows have another type.
In a table split by day, the one step and the check of stored types hold for each day by itself.

<a id="interface-TIME"></a>

**`TIME`** · `perf/factory_records.py:92` · constant · ×1 files · ×2 uses

```python
TIME
```

<a id="interface-CODER_FIGURES"></a>

**`CODER_FIGURES`** · `perf/factory_records.py:146-154` · constant · ×0 files · ×0 uses

```python
CODER_FIGURES
```

<a id="interface-CODER_FLOW"></a>

**`CODER_FLOW`** · `perf/factory_records.py:97-99` · constant · ×0 files · ×0 uses

```python
CODER_FLOW
```

<a id="interface-CODER_TIME"></a>

**`CODER_TIME`** · `perf/factory_records.py:136-145` · constant · ×0 files · ×0 uses

```python
CODER_TIME
```

<a id="interface-COMMON_COLUMNS"></a>

**`COMMON_COLUMNS`** · `perf/factory_records.py:29-35` · constant · ×0 files · ×0 uses

```python
COMMON_COLUMNS
```

<a id="interface-DIRECTORY_VARIABLE"></a>

**`DIRECTORY_VARIABLE`** · `perf/factory_records.py:27` · constant · ×0 files · ×0 uses

```python
DIRECTORY_VARIABLE
```

<a id="interface-DISCARDED"></a>

**`DISCARDED`** · `perf/factory_records.py:123` · constant · ×0 files · ×0 uses

```python
DISCARDED
```

<a id="interface-FLOW"></a>

**`FLOW`** · `perf/factory_records.py:108` · constant · ×0 files · ×0 uses

```python
FLOW
```

<a id="interface-GROWTH_WEEKS"></a>

**`GROWTH_WEEKS`** · `perf/factory_records.py:47` · constant · ×0 files · ×0 uses

```python
GROWTH_WEEKS
```

<a id="interface-LONGEST_CHAIN"></a>

**`LONGEST_CHAIN`** · `perf/factory_records.py:100-107` · constant · ×0 files · ×0 uses

```python
LONGEST_CHAIN
```

<a id="interface-ORCHESTRATOR_FIGURES"></a>

**`ORCHESTRATOR_FIGURES`** · `perf/factory_records.py:155-162` · constant · ×0 files · ×0 uses

```python
ORCHESTRATOR_FIGURES
```

<a id="interface-REVIEWER_FIGURES"></a>

**`REVIEWER_FIGURES`** · `perf/factory_records.py:163-170` · constant · ×0 files · ×0 uses

```python
REVIEWER_FIGURES
```

<a id="interface-RUNTIME_PARTS"></a>

**`RUNTIME_PARTS`** · `perf/factory_records.py:96` · constant · ×0 files · ×0 uses

```python
RUNTIME_PARTS
```

<a id="interface-SCOUT_FIGURES"></a>

**`SCOUT_FIGURES`** · `perf/factory_records.py:171` · constant · ×0 files · ×0 uses

```python
SCOUT_FIGURES
```

<a id="interface-SESSION_FIGURES"></a>

**`SESSION_FIGURES`** · `perf/factory_records.py:124-135` · constant · ×0 files · ×0 uses

```python
SESSION_FIGURES
```

<a id="interface-SEVERITY_COUNTS"></a>

**`SEVERITY_COUNTS`** · `perf/factory_records.py:94` · constant · ×0 files · ×0 uses

```python
SEVERITY_COUNTS
```

<a id="interface-SIZES_SCHEMA"></a>

**`SIZES_SCHEMA`** · `perf/factory_records.py:36-46` · constant · ×0 files · ×0 uses

```python
SIZES_SCHEMA
```

<a id="interface-TABLE_NAME_PATTERN"></a>

**`TABLE_NAME_PATTERN`** · `perf/factory_records.py:28` · constant · ×0 files · ×0 uses

```python
TABLE_NAME_PATTERN
```

<a id="interface-TASK_ROUNDS"></a>

**`TASK_ROUNDS`** · `perf/factory_records.py:109-122` · constant · ×0 files · ×0 uses

```python
TASK_ROUNDS
```

<a id="interface-WAKE_UPS"></a>

**`WAKE_UPS`** · `perf/factory_records.py:95` · constant · ×0 files · ×0 uses

```python
WAKE_UPS
```

<a id="interface-sizes"></a>

**`sizes`** · `perf/factory_records.py:370-379` · function · ×0 files · ×0 uses

```python
def sizes() -> pl.DataFrame
```

Describe every table found on disk, by name; `bytes_per_week` is null for one younger than `GROWTH_WEEKS`.
