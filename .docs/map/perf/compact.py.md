# `perf/compact.py`

Turn every finished day of raw performance records into Parquet and limit how much detail is kept.

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/recorder.py`](recorder.py.md)
- [`perf/store.py`](store.py.md)
- [`src/lib/foundation/machine_settings.py`](../src/lib/foundation/machine_settings.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GRACE_PERIOD`](#interface-GRACE_PERIOD) | constant | ×0 | ×0 |  | `perf/compact.py:38` |
| [`MAX_DETAIL_BYTES`](#interface-MAX_DETAIL_BYTES) | constant | ×0 | ×0 |  | `perf/compact.py:39` |
| [`compact`](#interface-compact) | function | ×0 | ×0 | Compact the days finished at `now`, then remove the detail beyond the limits. | `perf/compact.py:42-48` |

<a id="interface-GRACE_PERIOD"></a>

**`GRACE_PERIOD`** · `perf/compact.py:38` · constant · ×0 files · ×0 uses

```python
GRACE_PERIOD
```

<a id="interface-MAX_DETAIL_BYTES"></a>

**`MAX_DETAIL_BYTES`** · `perf/compact.py:39` · constant · ×0 files · ×0 uses

```python
MAX_DETAIL_BYTES
```

<a id="interface-compact"></a>

**`compact`** · `perf/compact.py:42-48` · function · ×0 files · ×0 uses

```python
def compact(now: datetime) -> None
```

Compact the days finished at `now`, then remove the detail beyond the limits.
