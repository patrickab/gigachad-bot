# `src/backend/machine_samples.py`

Samples what the whole machine is doing every few seconds, so that slow moments can be explained.

The backend server runs it. Each sample records load, memory, pressure and disk figures, what each kind of process used (backend, agents, gates, browsers and so on), the busiest other programs and each agent session.

Consumes:
- Linux `/proc` and `/sys/block`
- The factory's home folder, for the session ids and roles of agent processes
- The performance record writer of `lib.foundation.perf`

Provides:
- One `sample.machine` record per 10 s interval from one process per machine; the others stand by

Invariants:
- Command lines, paths and arguments never get into a record; a figure that cannot be read is left out
- An ended child's counters, which its parent's include, are taken out again so usage is counted once

State:
- A file lock in the performance data folder marks the sampling process
- The previous reading, each process's kind and known session roles are held in memory

Facts:
- Processes are classified by program name, uvicorn app name and script path ending: renaming a launcher or service script silently moves its usage to another kind
- A process keeps its kind while it runs the same program, also after its parent ended
- Everything below a gates or docker process counts to it
- The first sample after start only reads and records nothing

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
| [`KERNEL_THREAD_FLAG`](#interface-KERNEL_THREAD_FLAG) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:30` |
| [`Kind`](#interface-Kind) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:32-46` |
| [`LOCK_NAME`](#interface-LOCK_NAME) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:24` |
| [`MAX_BUSIEST_OUTSIDE`](#interface-MAX_BUSIEST_OUTSIDE) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:25` |
| [`MachineSampler`](#interface-MachineSampler) | class | ×0 | ×0 | Compares each reading of the machine with the one before and records the difference. | `src/backend/machine_samples.py:157-245` |
| [`PAGE_BYTES`](#interface-PAGE_BYTES) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:28` |
| [`SAMPLE_INTERVAL_SECONDS`](#interface-SAMPLE_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:23` |
| [`SECTOR_BYTES`](#interface-SECTOR_BYTES) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:29` |
| [`TICK_MS`](#interface-TICK_MS) | constant | ×0 | ×0 |  | `src/backend/machine_samples.py:27` |
| [`sample_forever`](#interface-sample_forever) | function | ×0 | ×0 | Sample the machine regularly, or stand by while another process does. | `src/backend/machine_samples.py:146-154` |

<a id="interface-KERNEL_THREAD_FLAG"></a>

**`KERNEL_THREAD_FLAG`** · `src/backend/machine_samples.py:30` · constant · ×0 files · ×0 uses

```python
KERNEL_THREAD_FLAG
```

<a id="interface-Kind"></a>

**`Kind`** · `src/backend/machine_samples.py:32-46` · constant · ×0 files · ×0 uses

```python
Kind
```

<a id="interface-LOCK_NAME"></a>

**`LOCK_NAME`** · `src/backend/machine_samples.py:24` · constant · ×0 files · ×0 uses

```python
LOCK_NAME
```

<a id="interface-MAX_BUSIEST_OUTSIDE"></a>

**`MAX_BUSIEST_OUTSIDE`** · `src/backend/machine_samples.py:25` · constant · ×0 files · ×0 uses

```python
MAX_BUSIEST_OUTSIDE
```

<a id="interface-MachineSampler"></a>

**`MachineSampler`** · `src/backend/machine_samples.py:157-245` · class · ×0 files · ×0 uses

```python
class MachineSampler
```

Compares each reading of the machine with the one before and records the difference.

<a id="interface-PAGE_BYTES"></a>

**`PAGE_BYTES`** · `src/backend/machine_samples.py:28` · constant · ×0 files · ×0 uses

```python
PAGE_BYTES
```

<a id="interface-SAMPLE_INTERVAL_SECONDS"></a>

**`SAMPLE_INTERVAL_SECONDS`** · `src/backend/machine_samples.py:23` · constant · ×0 files · ×0 uses

```python
SAMPLE_INTERVAL_SECONDS
```

<a id="interface-SECTOR_BYTES"></a>

**`SECTOR_BYTES`** · `src/backend/machine_samples.py:29` · constant · ×0 files · ×0 uses

```python
SECTOR_BYTES
```

<a id="interface-TICK_MS"></a>

**`TICK_MS`** · `src/backend/machine_samples.py:27` · constant · ×0 files · ×0 uses

```python
TICK_MS
```

<a id="interface-sample_forever"></a>

**`sample_forever`** · `src/backend/machine_samples.py:146-154` · function · ×0 files · ×0 uses

```python
async def sample_forever() -> None
```

Sample the machine regularly, or stand by while another process does.
