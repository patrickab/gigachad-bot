# `perf/factory_export.py`

`python -m perf.factory_export [--all]` brings the figure tables of `perf.factory_records` up to date.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/factory_records.py`](factory_records.py.md)
- [`src/lib/factory_client/factory_cli.py`](../src/lib/factory_client/factory_cli.py.md)
- [`src/lib/foundation/atomic_write.py`](../src/lib/foundation/atomic_write.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ACTION`](#interface-ACTION) | constant | ×0 | ×0 |  | `perf/factory_export.py:32` |
| [`FiguresAnswer`](#interface-FiguresAnswer) | class | ×0 | ×0 | The factory's figures: who computed them and their rows by table name. | `perf/factory_export.py:46-50` |
| [`KNOWN_VERSION`](#interface-KNOWN_VERSION) | constant | ×0 | ×0 |  | `perf/factory_export.py:33` |
| [`LAST_EXPORT_FILE`](#interface-LAST_EXPORT_FILE) | constant | ×0 | ×0 |  | `perf/factory_export.py:36` |
| [`LATE_RECORD_MARGIN`](#interface-LATE_RECORD_MARGIN) | constant | ×0 | ×0 |  | `perf/factory_export.py:35` |
| [`LastExport`](#interface-LastExport) | class | ×0 | ×0 | The last export that stored everything. | `perf/factory_export.py:54-57` |
| [`Row`](#interface-Row) | constant | ×0 | ×0 |  | `perf/factory_export.py:42` |
| [`Value`](#interface-Value) | constant | ×0 | ×0 |  | `perf/factory_export.py:41` |
| [`WRITE_ORDER`](#interface-WRITE_ORDER) | constant | ×0 | ×0 |  | `perf/factory_export.py:38` |
| [`export_figures`](#interface-export_figures) | function | ×0 | ×0 | Store what the factory's figures tell since the last export, or all of them. | `perf/factory_export.py:60-75` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/factory_export.py:160-167` |

<a id="interface-ACTION"></a>

**`ACTION`** · `perf/factory_export.py:32` · constant · ×0 files · ×0 uses

```python
ACTION
```

<a id="interface-FiguresAnswer"></a>

**`FiguresAnswer`** · `perf/factory_export.py:46-50` · class · ×0 files · ×0 uses

```python
class FiguresAnswer
```

The factory's figures: who computed them and their rows by table name.

<a id="interface-KNOWN_VERSION"></a>

**`KNOWN_VERSION`** · `perf/factory_export.py:33` · constant · ×0 files · ×0 uses

```python
KNOWN_VERSION
```

<a id="interface-LAST_EXPORT_FILE"></a>

**`LAST_EXPORT_FILE`** · `perf/factory_export.py:36` · constant · ×0 files · ×0 uses

```python
LAST_EXPORT_FILE
```

<a id="interface-LATE_RECORD_MARGIN"></a>

**`LATE_RECORD_MARGIN`** · `perf/factory_export.py:35` · constant · ×0 files · ×0 uses

```python
LATE_RECORD_MARGIN
```

<a id="interface-LastExport"></a>

**`LastExport`** · `perf/factory_export.py:54-57` · class · ×0 files · ×0 uses

```python
class LastExport
```

The last export that stored everything.

<a id="interface-Row"></a>

**`Row`** · `perf/factory_export.py:42` · constant · ×0 files · ×0 uses

```python
Row
```

<a id="interface-Value"></a>

**`Value`** · `perf/factory_export.py:41` · constant · ×0 files · ×0 uses

```python
Value
```

<a id="interface-WRITE_ORDER"></a>

**`WRITE_ORDER`** · `perf/factory_export.py:38` · constant · ×0 files · ×0 uses

```python
WRITE_ORDER
```

<a id="interface-export_figures"></a>

**`export_figures`** · `perf/factory_export.py:60-75` · function · ×0 files · ×0 uses

```python
async def export_figures(is_full: bool) -> None
```

Store what the factory's figures tell since the last export, or all of them.

<a id="interface-main"></a>

**`main`** · `perf/factory_export.py:160-167` · function · ×0 files · ×0 uses

```python
def main() -> None
```
