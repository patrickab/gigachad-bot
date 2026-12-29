# `perf/compact.py`

Turns finished days of raw performance records into Parquet with daily summaries and drops old detail.
Entry: `python -m perf.compact`, run by the backend or by hand

Raw records are JSON lines, one file per process and day; this command keeps them small and quick to read. The backend starts it, and it can be run by hand.

Consumes:
- Raw record files below the recording folder and the `perfDetailDays` machine setting

Provides:
- Per finished day a `records.parquet` and a `summary.parquet`; summaries stay after the detail is removed
- An atomic, fsynced and row-count checked Parquet write, which the factory records reuse

Invariants:
- Raw files are deleted only after both Parquet files are written, so a repeat after a crash doubles no record
- One file lock lets several processes run it safely

Facts:
- It takes no options and parses no arguments: `python -m perf.compact --help` compacts too
- A day is finished 10 minutes after its UTC end
- Detail goes when older than the setting, then oldest first while all detail exceeds 2 GiB
- Late raw files of a day whose detail is already removed are left in place, since its summary cannot be rebuilt
- A late raw file named like one already compacted for that day is ignored on read and then deleted; writers name the folder by the current UTC day at write time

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
