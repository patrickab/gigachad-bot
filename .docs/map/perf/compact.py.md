# `perf/compact.py`

Turn every finished day of raw performance records into Parquet and limit how much detail is kept.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/recorder.py`](recorder.py.md)
- [`perf/store.py`](store.py.md)
- [`src/lib/foundation/machine_settings.py`](../src/lib/foundation/machine_settings.py.md)

## Imported by

- [`perf/factory_records.py`](factory_records.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`write_parquet`](#interface-write_parquet) | function | ×1 | ×1 | Put `frame` at `path` in one step, once what reached the disk holds all its rows. | `perf/compact.py:83-96` |
| [`GRACE_PERIOD`](#interface-GRACE_PERIOD) | constant | ×0 | ×0 |  | `perf/compact.py:36` |
| [`MAX_DETAIL_BYTES`](#interface-MAX_DETAIL_BYTES) | constant | ×0 | ×0 |  | `perf/compact.py:37` |
| [`compact`](#interface-compact) | function | ×0 | ×0 | Compact the days finished at `now`, then remove the detail beyond the limits. | `perf/compact.py:40-46` |

<a id="interface-write_parquet"></a>

**`write_parquet`** · `perf/compact.py:83-96` · function · ×1 files · ×1 uses

```python
def write_parquet(frame: pl.DataFrame, path: Path) -> None
```

Put `frame` at `path` in one step, once what reached the disk holds all its rows.

<a id="interface-GRACE_PERIOD"></a>

**`GRACE_PERIOD`** · `perf/compact.py:36` · constant · ×0 files · ×0 uses

```python
GRACE_PERIOD
```

<a id="interface-MAX_DETAIL_BYTES"></a>

**`MAX_DETAIL_BYTES`** · `perf/compact.py:37` · constant · ×0 files · ×0 uses

```python
MAX_DETAIL_BYTES
```

<a id="interface-compact"></a>

**`compact`** · `perf/compact.py:40-46` · function · ×0 files · ×0 uses

```python
def compact(now: datetime) -> None
```

Compact the days finished at `now`, then remove the detail beyond the limits.
