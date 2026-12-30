# `perf/factory_export.py`

Command that copies the agent factory's figures and reviews and the app's workspace reviews into lasting records.
Entry: `python -m perf.factory_export [--all]`

The factory can forget a wave, so its figures, review findings and review texts are stored apart for later analysis. The backend starts it, and it can be run by hand; `--all` asks for every wave the factory still holds.

Consumes:
- The factory actions `figures.export`, `reviews.findings` and `reviews.texts`, answer version 1
- Ended workspace review rounds in the database of `GIGACHAD_DATABASE_URL`
- The tables declared by the factory records and review records modules

Provides:
- Up-to-date record tables; skipped parts (no factory, unknown action, no database) are said in one line
- A non-zero exit with all causes when a part fails, after the other parts had their turn

Invariants:
- The last-export file is removed before writing and written again only when the whole factory export succeeded, so a broken run is followed by a full one
- Waves are written last, because the next export starts from the newest stored wave
- All figure frames are built before the first write, so a row that does not fit stores none of them

State:
- `last-export.json` in the factory records folder holds the factory release of the last complete export

Facts:
- An export asks again for waves that ended up to 7 days before the newest stored one, and for everything after a release change or when no findings are stored
- Review texts are fetched only for answered reviews without a stored text, 50 per call, never for scope `unchanged`
- A newer answer version raises
- Database rows are written only when new or changed, ignoring release, export time and commit

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/factory_records.py`](factory_records.py.md)
- [`perf/review_records.py`](review_records.py.md)
- [`perf/tool_calls.py`](tool_calls.py.md)
- [`src/lib/factory_client/factory_cli.py`](../src/lib/factory_client/factory_cli.py.md)
- [`src/lib/foundation/atomic_write.py`](../src/lib/foundation/atomic_write.py.md)
- [`src/lib/foundation/git.py`](../src/lib/foundation/git.py.md)
- [`src/lib/storage/db_schema.py`](../src/lib/storage/db_schema.py.md)
- [`src/lib/threads/workspace_reviews.py`](../src/lib/threads/workspace_reviews.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Answer`](#interface-Answer) | class | ×0 | ×0 | The factory's answer to one action: who computed it and its lists of rows by their name in the answer. | `perf/factory_export.py:70-74` |
| [`FIGURES_ACTION`](#interface-FIGURES_ACTION) | constant | ×0 | ×0 |  | `perf/factory_export.py:47` |
| [`FINDINGS_ACTION`](#interface-FINDINGS_ACTION) | constant | ×0 | ×0 |  | `perf/factory_export.py:48` |
| [`FiguresAnswer`](#interface-FiguresAnswer) | class | ×0 | ×0 | The factory's figures: who computed them and their rows by table name, without a table its release lacks. | `perf/factory_export.py:78-82` |
| [`KNOWN_VERSION`](#interface-KNOWN_VERSION) | constant | ×0 | ×0 |  | `perf/factory_export.py:50` |
| [`LAST_EXPORT_FILE`](#interface-LAST_EXPORT_FILE) | constant | ×0 | ×0 |  | `perf/factory_export.py:54` |
| [`LATER_LISTS`](#interface-LATER_LISTS) | constant | ×0 | ×0 |  | `perf/factory_export.py:59` |
| [`LATE_RECORD_MARGIN`](#interface-LATE_RECORD_MARGIN) | constant | ×0 | ×0 |  | `perf/factory_export.py:53` |
| [`LastExport`](#interface-LastExport) | class | ×0 | ×0 | The last export that stored everything. | `perf/factory_export.py:86-89` |
| [`MAX_TEXTS_PER_CALL`](#interface-MAX_TEXTS_PER_CALL) | constant | ×0 | ×0 |  | `perf/factory_export.py:51` |
| [`REPOSITORY`](#interface-REPOSITORY) | constant | ×0 | ×0 |  | `perf/factory_export.py:33` |
| [`Row`](#interface-Row) | constant | ×0 | ×0 |  | `perf/factory_export.py:66` |
| [`STORING_COLUMNS`](#interface-STORING_COLUMNS) | constant | ×0 | ×0 |  | `perf/factory_export.py:62` |
| [`TEXTS_ACTION`](#interface-TEXTS_ACTION) | constant | ×0 | ×0 |  | `perf/factory_export.py:49` |
| [`UNCHANGED_SCOPE`](#interface-UNCHANGED_SCOPE) | constant | ×0 | ×0 |  | `perf/factory_export.py:60` |
| [`Value`](#interface-Value) | constant | ×0 | ×0 |  | `perf/factory_export.py:65` |
| [`WORKSPACE_REVIEWS_LIST`](#interface-WORKSPACE_REVIEWS_LIST) | constant | ×0 | ×0 |  | `perf/factory_export.py:57` |
| [`WRITE_ORDER`](#interface-WRITE_ORDER) | constant | ×0 | ×0 |  | `perf/factory_export.py:56` |
| [`export_records`](#interface-export_records) | function | ×0 | ×0 | Store what the factory and the database tell since the last export, or all of it. | `perf/factory_export.py:92-106` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/factory_export.py:367-370` |

<a id="interface-Answer"></a>

**`Answer`** · `perf/factory_export.py:70-74` · class · ×0 files · ×0 uses

```python
class Answer
```

The factory's answer to one action: who computed it and its lists of rows by their name in the answer.

<a id="interface-FIGURES_ACTION"></a>

**`FIGURES_ACTION`** · `perf/factory_export.py:47` · constant · ×0 files · ×0 uses

```python
FIGURES_ACTION
```

<a id="interface-FINDINGS_ACTION"></a>

**`FINDINGS_ACTION`** · `perf/factory_export.py:48` · constant · ×0 files · ×0 uses

```python
FINDINGS_ACTION
```

<a id="interface-FiguresAnswer"></a>

**`FiguresAnswer`** · `perf/factory_export.py:78-82` · class · ×0 files · ×0 uses

```python
class FiguresAnswer
```

The factory's figures: who computed them and their rows by table name, without a table its release lacks.

<a id="interface-KNOWN_VERSION"></a>

**`KNOWN_VERSION`** · `perf/factory_export.py:50` · constant · ×0 files · ×0 uses

```python
KNOWN_VERSION
```

<a id="interface-LAST_EXPORT_FILE"></a>

**`LAST_EXPORT_FILE`** · `perf/factory_export.py:54` · constant · ×0 files · ×0 uses

```python
LAST_EXPORT_FILE
```

<a id="interface-LATER_LISTS"></a>

**`LATER_LISTS`** · `perf/factory_export.py:59` · constant · ×0 files · ×0 uses

```python
LATER_LISTS
```

<a id="interface-LATE_RECORD_MARGIN"></a>

**`LATE_RECORD_MARGIN`** · `perf/factory_export.py:53` · constant · ×0 files · ×0 uses

```python
LATE_RECORD_MARGIN
```

<a id="interface-LastExport"></a>

**`LastExport`** · `perf/factory_export.py:86-89` · class · ×0 files · ×0 uses

```python
class LastExport
```

The last export that stored everything.

<a id="interface-MAX_TEXTS_PER_CALL"></a>

**`MAX_TEXTS_PER_CALL`** · `perf/factory_export.py:51` · constant · ×0 files · ×0 uses

```python
MAX_TEXTS_PER_CALL
```

<a id="interface-REPOSITORY"></a>

**`REPOSITORY`** · `perf/factory_export.py:33` · constant · ×0 files · ×0 uses

```python
REPOSITORY
```

<a id="interface-Row"></a>

**`Row`** · `perf/factory_export.py:66` · constant · ×0 files · ×0 uses

```python
Row
```

<a id="interface-STORING_COLUMNS"></a>

**`STORING_COLUMNS`** · `perf/factory_export.py:62` · constant · ×0 files · ×0 uses

```python
STORING_COLUMNS
```

<a id="interface-TEXTS_ACTION"></a>

**`TEXTS_ACTION`** · `perf/factory_export.py:49` · constant · ×0 files · ×0 uses

```python
TEXTS_ACTION
```

<a id="interface-UNCHANGED_SCOPE"></a>

**`UNCHANGED_SCOPE`** · `perf/factory_export.py:60` · constant · ×0 files · ×0 uses

```python
UNCHANGED_SCOPE
```

<a id="interface-Value"></a>

**`Value`** · `perf/factory_export.py:65` · constant · ×0 files · ×0 uses

```python
Value
```

<a id="interface-WORKSPACE_REVIEWS_LIST"></a>

**`WORKSPACE_REVIEWS_LIST`** · `perf/factory_export.py:57` · constant · ×0 files · ×0 uses

```python
WORKSPACE_REVIEWS_LIST
```

<a id="interface-WRITE_ORDER"></a>

**`WRITE_ORDER`** · `perf/factory_export.py:56` · constant · ×0 files · ×0 uses

```python
WRITE_ORDER
```

<a id="interface-export_records"></a>

**`export_records`** · `perf/factory_export.py:92-106` · function · ×0 files · ×0 uses

```python
async def export_records(is_full: bool) -> None
```

Store what the factory and the database tell since the last export, or all of it.

Raises an ExceptionGroup of the failures once every part had its turn.

<a id="interface-main"></a>

**`main`** · `perf/factory_export.py:367-370` · function · ×0 files · ×0 uses

```python
def main() -> None
```
