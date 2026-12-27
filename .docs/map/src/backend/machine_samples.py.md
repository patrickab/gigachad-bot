# `src/backend/machine_samples.py`

Records about every 10 s what the whole machine was doing, so that a slow record can be explained by its moment.

## Directory

- [`src/backend/`](../backend.md)

## Imports

- [`src/lib/factory_client/factory_changes.py`](../lib/factory_client/factory_changes.py.md)
- [`src/lib/foundation/background.py`](../lib/foundation/background.py.md)
- [`src/lib/foundation/perf.py`](../lib/foundation/perf.py.md)

## Imported by

- [`src/backend/server.py`](server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KERNEL_THREAD_FLAG`](#interface-KERNEL_THREAD_FLAG) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:37` |
| [`Kind`](#interface-Kind) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:39-53` |
| [`LOCK_NAME`](#interface-LOCK_NAME) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:31` |
| [`MAX_BUSIEST_OUTSIDE`](#interface-MAX_BUSIEST_OUTSIDE) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:32` |
| [`MachineSampler`](#interface-MachineSampler) | class | ×0 | ×0 | Compares each reading of the machine with the one before and records the difference. | `src/backend/machine_samples.py:163-251` |
| [`PAGE_BYTES`](#interface-PAGE_BYTES) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:35` |
| [`SAMPLE_INTERVAL_SECONDS`](#interface-SAMPLE_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:30` |
| [`SECTOR_BYTES`](#interface-SECTOR_BYTES) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:36` |
| [`TICK_MS`](#interface-TICK_MS) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:34` |
| [`sample_forever`](#interface-sample_forever) | function | ×0 | ×0 | Sample the machine regularly, or stand by while another process does. | `src/backend/machine_samples.py:152-160` |

<a id="interface-KERNEL_THREAD_FLAG"></a>

**`KERNEL_THREAD_FLAG`** · `src/backend/machine_samples.py:37` · constant · ×0 files · ×0 uses

```python
KERNEL_THREAD_FLAG
```

<a id="interface-Kind"></a>

**`Kind`** · `src/backend/machine_samples.py:39-53` · constant · ×0 files · ×0 uses

```python
Kind
```

<a id="interface-LOCK_NAME"></a>

**`LOCK_NAME`** · `src/backend/machine_samples.py:31` · constant · ×0 files · ×0 uses

```python
LOCK_NAME
```

<a id="interface-MAX_BUSIEST_OUTSIDE"></a>

**`MAX_BUSIEST_OUTSIDE`** · `src/backend/machine_samples.py:32` · constant · ×0 files · ×0 uses

```python
MAX_BUSIEST_OUTSIDE
```

<a id="interface-MachineSampler"></a>

**`MachineSampler`** · `src/backend/machine_samples.py:163-251` · class · ×0 files · ×0 uses

```python
class MachineSampler
```

Compares each reading of the machine with the one before and records the difference.

<a id="interface-PAGE_BYTES"></a>

**`PAGE_BYTES`** · `src/backend/machine_samples.py:35` · constant · ×0 files · ×0 uses

```python
PAGE_BYTES
```

<a id="interface-SAMPLE_INTERVAL_SECONDS"></a>

**`SAMPLE_INTERVAL_SECONDS`** · `src/backend/machine_samples.py:30` · constant · ×0 files · ×0 uses

```python
SAMPLE_INTERVAL_SECONDS
```

<a id="interface-SECTOR_BYTES"></a>

**`SECTOR_BYTES`** · `src/backend/machine_samples.py:36` · constant · ×0 files · ×0 uses

```python
SECTOR_BYTES
```

<a id="interface-TICK_MS"></a>

**`TICK_MS`** · `src/backend/machine_samples.py:34` · constant · ×0 files · ×0 uses

```python
TICK_MS
```

<a id="interface-sample_forever"></a>

**`sample_forever`** · `src/backend/machine_samples.py:152-160` · function · ×0 files · ×0 uses

```python
async def sample_forever() -> None
```

Sample the machine regularly, or stand by while another process does.
