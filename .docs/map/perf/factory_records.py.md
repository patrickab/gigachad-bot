# `perf/factory_records.py`

Keeps records of the agent factory for good, one table per kind of record, and reads them as polars frames.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/compact.py`](compact.py.md)
- [`perf/recorder.py`](recorder.py.md)

## Imported by

- [`perf/factory_export.py`](factory_export.py.md)
- [`skills/analyze-factory/frames.py`](../skills/analyze-factory/frames.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENTS`](#interface-AGENTS) | constant | ×2 | ×3 |  | `perf/factory_records.py:223-247` |
| [`GATES`](#interface-GATES) | constant | ×2 | ×3 |  | `perf/factory_records.py:279-302` |
| [`REVIEWS`](#interface-REVIEWS) | constant | ×2 | ×3 |  | `perf/factory_records.py:248-278` |
| [`TASKS`](#interface-TASKS) | constant | ×2 | ×4 |  | `perf/factory_records.py:199-222` |
| [`WAVES`](#interface-WAVES) | constant | ×2 | ×5 |  | `perf/factory_records.py:166-198` |
| [`scan`](#interface-scan) | function | ×2 | ×7 | Read all rows ever stored, one per key, as they are now; a column or struct field never stored is null. | `perf/factory_records.py:305-319` |
| [`Table`](#interface-Table) | class | ×1 | ×1 | A kind of record. | `perf/factory_records.py:49-82` |
| [`root_dir`](#interface-root_dir) | function | ×1 | ×1 | Return the folder all records and their export's state lie in. | `perf/factory_records.py:354-358` |
| [`upsert`](#interface-upsert) | function | ×1 | ×1 | Store `rows`, each replacing the stored row of its key as a whole, in one step for readers and after a crash. | `perf/factory_records.py:322-340` |
| [`CODER_FIGURES`](#interface-CODER_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:139-147` |
| [`CODER_FLOW`](#interface-CODER_FLOW) | constant | ×0 | ×0 |  | `perf/factory_records.py:90-92` |
| [`CODER_TIME`](#interface-CODER_TIME) | constant | ×0 | ×0 |  | `perf/factory_records.py:129-138` |
| [`COMMON_COLUMNS`](#interface-COMMON_COLUMNS) | constant | ×0 | ×0 |  | `perf/factory_records.py:27-33` |
| [`DIRECTORY_VARIABLE`](#interface-DIRECTORY_VARIABLE) | constant | ×0 | ×0 |  | `perf/factory_records.py:25` |
| [`DISCARDED`](#interface-DISCARDED) | constant | ×0 | ×0 |  | `perf/factory_records.py:116` |
| [`FLOW`](#interface-FLOW) | constant | ×0 | ×0 |  | `perf/factory_records.py:101` |
| [`GROWTH_WEEKS`](#interface-GROWTH_WEEKS) | constant | ×0 | ×0 |  | `perf/factory_records.py:45` |
| [`LONGEST_CHAIN`](#interface-LONGEST_CHAIN) | constant | ×0 | ×0 |  | `perf/factory_records.py:93-100` |
| [`ORCHESTRATOR_FIGURES`](#interface-ORCHESTRATOR_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:148-155` |
| [`REVIEWER_FIGURES`](#interface-REVIEWER_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:156-163` |
| [`RUNTIME_PARTS`](#interface-RUNTIME_PARTS) | constant | ×0 | ×0 |  | `perf/factory_records.py:89` |
| [`SCOUT_FIGURES`](#interface-SCOUT_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:164` |
| [`SESSION_FIGURES`](#interface-SESSION_FIGURES) | constant | ×0 | ×0 |  | `perf/factory_records.py:117-128` |
| [`SEVERITY_COUNTS`](#interface-SEVERITY_COUNTS) | constant | ×0 | ×0 |  | `perf/factory_records.py:87` |
| [`SIZES_SCHEMA`](#interface-SIZES_SCHEMA) | constant | ×0 | ×0 |  | `perf/factory_records.py:34-44` |
| [`TABLE_NAME_PATTERN`](#interface-TABLE_NAME_PATTERN) | constant | ×0 | ×0 |  | `perf/factory_records.py:26` |
| [`TASK_ROUNDS`](#interface-TASK_ROUNDS) | constant | ×0 | ×0 |  | `perf/factory_records.py:102-115` |
| [`TIME`](#interface-TIME) | constant | ×0 | ×0 |  | `perf/factory_records.py:85` |
| [`WAKE_UPS`](#interface-WAKE_UPS) | constant | ×0 | ×0 |  | `perf/factory_records.py:88` |
| [`sizes`](#interface-sizes) | function | ×0 | ×0 | Describe every table found on disk, by name; `bytes_per_week` is null for one younger than `GROWTH_WEEKS`. | `perf/factory_records.py:343-351` |

<a id="interface-AGENTS"></a>

**`AGENTS`** · `perf/factory_records.py:223-247` · constant · ×2 files · ×3 uses

```python
AGENTS
```

<a id="interface-GATES"></a>

**`GATES`** · `perf/factory_records.py:279-302` · constant · ×2 files · ×3 uses

```python
GATES
```

<a id="interface-REVIEWS"></a>

**`REVIEWS`** · `perf/factory_records.py:248-278` · constant · ×2 files · ×3 uses

```python
REVIEWS
```

<a id="interface-TASKS"></a>

**`TASKS`** · `perf/factory_records.py:199-222` · constant · ×2 files · ×4 uses

```python
TASKS
```

<a id="interface-WAVES"></a>

**`WAVES`** · `perf/factory_records.py:166-198` · constant · ×2 files · ×5 uses

```python
WAVES
```

<a id="interface-scan"></a>

**`scan`** · `perf/factory_records.py:305-319` · function · ×2 files · ×7 uses

```python
def scan(table: Table) -> pl.LazyFrame
```

Read all rows ever stored, one per key, as they are now; a column or struct field never stored is null.

<a id="interface-Table"></a>

**`Table`** · `perf/factory_records.py:49-82` · class · ×1 files · ×1 uses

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

<a id="interface-root_dir"></a>

**`root_dir`** · `perf/factory_records.py:354-358` · function · ×1 files · ×1 uses

```python
def root_dir() -> Path
```

Return the folder all records and their export's state lie in.

<a id="interface-upsert"></a>

**`upsert`** · `perf/factory_records.py:322-340` · function · ×1 files · ×1 uses

```python
def upsert(table: Table, rows: pl.DataFrame) -> None
```

Store `rows`, each replacing the stored row of its key as a whole, in one step for readers and after a crash.

Raises ValueError and stores nothing when `rows` do not fit the table or the stored rows have another type.

<a id="interface-CODER_FIGURES"></a>

**`CODER_FIGURES`** · `perf/factory_records.py:139-147` · constant · ×0 files · ×0 uses

```python
CODER_FIGURES
```

<a id="interface-CODER_FLOW"></a>

**`CODER_FLOW`** · `perf/factory_records.py:90-92` · constant · ×0 files · ×0 uses

```python
CODER_FLOW
```

<a id="interface-CODER_TIME"></a>

**`CODER_TIME`** · `perf/factory_records.py:129-138` · constant · ×0 files · ×0 uses

```python
CODER_TIME
```

<a id="interface-COMMON_COLUMNS"></a>

**`COMMON_COLUMNS`** · `perf/factory_records.py:27-33` · constant · ×0 files · ×0 uses

```python
COMMON_COLUMNS
```

<a id="interface-DIRECTORY_VARIABLE"></a>

**`DIRECTORY_VARIABLE`** · `perf/factory_records.py:25` · constant · ×0 files · ×0 uses

```python
DIRECTORY_VARIABLE
```

<a id="interface-DISCARDED"></a>

**`DISCARDED`** · `perf/factory_records.py:116` · constant · ×0 files · ×0 uses

```python
DISCARDED
```

<a id="interface-FLOW"></a>

**`FLOW`** · `perf/factory_records.py:101` · constant · ×0 files · ×0 uses

```python
FLOW
```

<a id="interface-GROWTH_WEEKS"></a>

**`GROWTH_WEEKS`** · `perf/factory_records.py:45` · constant · ×0 files · ×0 uses

```python
GROWTH_WEEKS
```

<a id="interface-LONGEST_CHAIN"></a>

**`LONGEST_CHAIN`** · `perf/factory_records.py:93-100` · constant · ×0 files · ×0 uses

```python
LONGEST_CHAIN
```

<a id="interface-ORCHESTRATOR_FIGURES"></a>

**`ORCHESTRATOR_FIGURES`** · `perf/factory_records.py:148-155` · constant · ×0 files · ×0 uses

```python
ORCHESTRATOR_FIGURES
```

<a id="interface-REVIEWER_FIGURES"></a>

**`REVIEWER_FIGURES`** · `perf/factory_records.py:156-163` · constant · ×0 files · ×0 uses

```python
REVIEWER_FIGURES
```

<a id="interface-RUNTIME_PARTS"></a>

**`RUNTIME_PARTS`** · `perf/factory_records.py:89` · constant · ×0 files · ×0 uses

```python
RUNTIME_PARTS
```

<a id="interface-SCOUT_FIGURES"></a>

**`SCOUT_FIGURES`** · `perf/factory_records.py:164` · constant · ×0 files · ×0 uses

```python
SCOUT_FIGURES
```

<a id="interface-SESSION_FIGURES"></a>

**`SESSION_FIGURES`** · `perf/factory_records.py:117-128` · constant · ×0 files · ×0 uses

```python
SESSION_FIGURES
```

<a id="interface-SEVERITY_COUNTS"></a>

**`SEVERITY_COUNTS`** · `perf/factory_records.py:87` · constant · ×0 files · ×0 uses

```python
SEVERITY_COUNTS
```

<a id="interface-SIZES_SCHEMA"></a>

**`SIZES_SCHEMA`** · `perf/factory_records.py:34-44` · constant · ×0 files · ×0 uses

```python
SIZES_SCHEMA
```

<a id="interface-TABLE_NAME_PATTERN"></a>

**`TABLE_NAME_PATTERN`** · `perf/factory_records.py:26` · constant · ×0 files · ×0 uses

```python
TABLE_NAME_PATTERN
```

<a id="interface-TASK_ROUNDS"></a>

**`TASK_ROUNDS`** · `perf/factory_records.py:102-115` · constant · ×0 files · ×0 uses

```python
TASK_ROUNDS
```

<a id="interface-TIME"></a>

**`TIME`** · `perf/factory_records.py:85` · constant · ×0 files · ×0 uses

```python
TIME
```

<a id="interface-WAKE_UPS"></a>

**`WAKE_UPS`** · `perf/factory_records.py:88` · constant · ×0 files · ×0 uses

```python
WAKE_UPS
```

<a id="interface-sizes"></a>

**`sizes`** · `perf/factory_records.py:343-351` · function · ×0 files · ×0 uses

```python
def sizes() -> pl.DataFrame
```

Describe every table found on disk, by name; `bytes_per_week` is null for one younger than `GROWTH_WEEKS`.
