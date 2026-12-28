# `perf/factory_export.py`

`python -m perf.factory_export [--all]` brings the tables of `perf.factory_records` and `perf.review_records` up to…

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/factory_records.py`](factory_records.py.md)
- [`perf/review_records.py`](review_records.py.md)
- [`src/lib/factory_client/factory_cli.py`](../src/lib/factory_client/factory_cli.py.md)
- [`src/lib/foundation/atomic_write.py`](../src/lib/foundation/atomic_write.py.md)
- [`src/lib/foundation/git.py`](../src/lib/foundation/git.py.md)
- [`src/lib/storage/db_schema.py`](../src/lib/storage/db_schema.py.md)
- [`src/lib/threads/workspace_reviews.py`](../src/lib/threads/workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Answer`](#interface-Answer) | class | ×0 | ×0 | The factory's answer to one action: who computed it and its lists of rows by their name in the answer. | `perf/factory_export.py:68-72` |
| [`FIGURES_ACTION`](#interface-FIGURES_ACTION) | constant | ×0 | ×0 |  | `perf/factory_export.py:45` |
| [`FINDINGS_ACTION`](#interface-FINDINGS_ACTION) | constant | ×0 | ×0 |  | `perf/factory_export.py:46` |
| [`FiguresAnswer`](#interface-FiguresAnswer) | class | ×0 | ×0 | The factory's figures: who computed them and their rows by table name, without a table its release lacks. | `perf/factory_export.py:76-80` |
| [`KNOWN_VERSION`](#interface-KNOWN_VERSION) | constant | ×0 | ×0 |  | `perf/factory_export.py:48` |
| [`LAST_EXPORT_FILE`](#interface-LAST_EXPORT_FILE) | constant | ×0 | ×0 |  | `perf/factory_export.py:52` |
| [`LATER_LISTS`](#interface-LATER_LISTS) | constant | ×0 | ×0 |  | `perf/factory_export.py:57` |
| [`LATE_RECORD_MARGIN`](#interface-LATE_RECORD_MARGIN) | constant | ×0 | ×0 |  | `perf/factory_export.py:51` |
| [`LastExport`](#interface-LastExport) | class | ×0 | ×0 | The last export that stored everything. | `perf/factory_export.py:84-87` |
| [`MAX_TEXTS_PER_CALL`](#interface-MAX_TEXTS_PER_CALL) | constant | ×0 | ×0 |  | `perf/factory_export.py:49` |
| [`REPOSITORY`](#interface-REPOSITORY) | constant | ×0 | ×0 |  | `perf/factory_export.py:31` |
| [`Row`](#interface-Row) | constant | ×0 | ×0 |  | `perf/factory_export.py:64` |
| [`STORING_COLUMNS`](#interface-STORING_COLUMNS) | constant | ×0 | ×0 |  | `perf/factory_export.py:60` |
| [`TEXTS_ACTION`](#interface-TEXTS_ACTION) | constant | ×0 | ×0 |  | `perf/factory_export.py:47` |
| [`UNCHANGED_SCOPE`](#interface-UNCHANGED_SCOPE) | constant | ×0 | ×0 |  | `perf/factory_export.py:58` |
| [`Value`](#interface-Value) | constant | ×0 | ×0 |  | `perf/factory_export.py:63` |
| [`WORKSPACE_REVIEWS_LIST`](#interface-WORKSPACE_REVIEWS_LIST) | constant | ×0 | ×0 |  | `perf/factory_export.py:55` |
| [`WRITE_ORDER`](#interface-WRITE_ORDER) | constant | ×0 | ×0 |  | `perf/factory_export.py:54` |
| [`export_records`](#interface-export_records) | function | ×0 | ×0 | Store what the factory and the database tell since the last export, or all of it. | `perf/factory_export.py:90-102` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/factory_export.py:344-347` |

<a id="interface-Answer"></a>

**`Answer`** · `perf/factory_export.py:68-72` · class · ×0 files · ×0 uses

```python
class Answer
```

The factory's answer to one action: who computed it and its lists of rows by their name in the answer.

<a id="interface-FIGURES_ACTION"></a>

**`FIGURES_ACTION`** · `perf/factory_export.py:45` · constant · ×0 files · ×0 uses

```python
FIGURES_ACTION
```

<a id="interface-FINDINGS_ACTION"></a>

**`FINDINGS_ACTION`** · `perf/factory_export.py:46` · constant · ×0 files · ×0 uses

```python
FINDINGS_ACTION
```

<a id="interface-FiguresAnswer"></a>

**`FiguresAnswer`** · `perf/factory_export.py:76-80` · class · ×0 files · ×0 uses

```python
class FiguresAnswer
```

The factory's figures: who computed them and their rows by table name, without a table its release lacks.

<a id="interface-KNOWN_VERSION"></a>

**`KNOWN_VERSION`** · `perf/factory_export.py:48` · constant · ×0 files · ×0 uses

```python
KNOWN_VERSION
```

<a id="interface-LAST_EXPORT_FILE"></a>

**`LAST_EXPORT_FILE`** · `perf/factory_export.py:52` · constant · ×0 files · ×0 uses

```python
LAST_EXPORT_FILE
```

<a id="interface-LATER_LISTS"></a>

**`LATER_LISTS`** · `perf/factory_export.py:57` · constant · ×0 files · ×0 uses

```python
LATER_LISTS
```

<a id="interface-LATE_RECORD_MARGIN"></a>

**`LATE_RECORD_MARGIN`** · `perf/factory_export.py:51` · constant · ×0 files · ×0 uses

```python
LATE_RECORD_MARGIN
```

<a id="interface-LastExport"></a>

**`LastExport`** · `perf/factory_export.py:84-87` · class · ×0 files · ×0 uses

```python
class LastExport
```

The last export that stored everything.

<a id="interface-MAX_TEXTS_PER_CALL"></a>

**`MAX_TEXTS_PER_CALL`** · `perf/factory_export.py:49` · constant · ×0 files · ×0 uses

```python
MAX_TEXTS_PER_CALL
```

<a id="interface-REPOSITORY"></a>

**`REPOSITORY`** · `perf/factory_export.py:31` · constant · ×0 files · ×0 uses

```python
REPOSITORY
```

<a id="interface-Row"></a>

**`Row`** · `perf/factory_export.py:64` · constant · ×0 files · ×0 uses

```python
Row
```

<a id="interface-STORING_COLUMNS"></a>

**`STORING_COLUMNS`** · `perf/factory_export.py:60` · constant · ×0 files · ×0 uses

```python
STORING_COLUMNS
```

<a id="interface-TEXTS_ACTION"></a>

**`TEXTS_ACTION`** · `perf/factory_export.py:47` · constant · ×0 files · ×0 uses

```python
TEXTS_ACTION
```

<a id="interface-UNCHANGED_SCOPE"></a>

**`UNCHANGED_SCOPE`** · `perf/factory_export.py:58` · constant · ×0 files · ×0 uses

```python
UNCHANGED_SCOPE
```

<a id="interface-Value"></a>

**`Value`** · `perf/factory_export.py:63` · constant · ×0 files · ×0 uses

```python
Value
```

<a id="interface-WORKSPACE_REVIEWS_LIST"></a>

**`WORKSPACE_REVIEWS_LIST`** · `perf/factory_export.py:55` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REVIEWS_LIST
```

<a id="interface-WRITE_ORDER"></a>

**`WRITE_ORDER`** · `perf/factory_export.py:54` · constant · ×0 files · ×0 uses

```python
WRITE_ORDER
```

<a id="interface-export_records"></a>

**`export_records`** · `perf/factory_export.py:90-102` · function · ×0 files · ×0 uses

```python
async def export_records(is_full: bool) -> None
```

Store what the factory and the database tell since the last export, or all of it.

Raises an ExceptionGroup of the failures once every part had its turn.

<a id="interface-main"></a>

**`main`** · `perf/factory_export.py:344-347` · function · ×0 files · ×0 uses

```python
def main() -> None
```
