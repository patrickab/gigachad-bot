# `perf/recorder.py`

Records timings and sizes measured in the app's Python processes as one JSON line per event.

It is the writing side of performance measurement; the reports read what it writes. A process turns it on once, and a background thread writes the buffered records about every second.

Consumes:
- `GIGACHAD_PERF_INSTANCE` (unset and no instance given: nothing is recorded) and `GIGACHAD_PERF_DIR`
- The commit of a git checkout, `unknown` without one

Provides:
- Events, timed blocks and per-minute tallies of frequent events in `raw/<UTC day>/<process>-<pid>-<random>.jsonl`
- A trace per user action, and model wait time counted apart from the action's own
- The recording folder and the app's state folder

Invariants:
- Recording never raises or blocks: what does not fit or cannot be written is dropped with one warning
- `area` of a model wait starts with `model.`, which the reports rely on
- The line format matches the TypeScript recorder (`perf/record-cases.json`)

State:
- One recorder per process with its buffer and tallies; the current action in a context variable

Facts:
- Starting removes the instance variable from the environment, so child processes do not record as this instance
- A half-written line is truncated away, so a full disk does not join two lines
- The action context is restored by `set`, not `reset`, which raises when a streamed answer ends in another context
- A value JSON cannot hold, such as NaN, loses that record
- An agent's browser is recorded as instance `agent`, except in a preview
- It uses the standard library only; polars stays on the reading side

## Directory

- [`perf/`](../perf.md)

## Imported by

- [`perf/bench/bundle_size.py`](bench/bundle_size.py.md)
- [`perf/bench/canvas.py`](bench/canvas.py.md)
- [`perf/bench/common.py`](bench/common.py.md)
- [`perf/bench/page.py`](bench/page.py.md)
- [`perf/bench/static_builds.py`](bench/static_builds.py.md)
- [`perf/compact.py`](compact.py.md)
- [`perf/factory_records.py`](factory_records.py.md)
- [`perf/report_parts.py`](report_parts.py.md)
- [`perf/store.py`](store.py.md)
- [`src/lib/foundation/perf.py`](../src/lib/foundation/perf.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`record`](#interface-record) | function | ×8 | ×9 | Record one event that ended *at*, by default now. | `perf/recorder.py:275-306` |
| [`data_dir`](#interface-data_dir) | function | ×6 | ×11 | The folder all instances of this machine record into. | `perf/recorder.py:235-239` |
| [`start_recording`](#interface-start_recording) | function | ×5 | ×4 | Record from now on, as *instance* or else the one the environment names; without either recording stays off. | `perf/recorder.py:242-258` |
| [`Instance`](#interface-Instance) | constant | ×4 | ×9 |  | `perf/recorder.py:26` |
| [`is_recording`](#interface-is_recording) | function | ×3 | ×2 |  | `perf/recorder.py:271-272` |
| [`stop_recording`](#interface-stop_recording) | function | ×3 | ×2 | Write what is buffered and stop. | `perf/recorder.py:261-268` |
| [`Action`](#interface-Action) | class | ×2 | ×1 | One user action, such as a request: its trace and the time it waited for models. | `perf/recorder.py:86-106` |
| [`Outcome`](#interface-Outcome) | constant | ×2 | ×2 |  | `perf/recorder.py:27` |
| [`action`](#interface-action) | function | ×2 | ×1 | Make *trace* the current one for the block, a new one when it is None or invalid. | `perf/recorder.py:343-352` |
| [`tally`](#interface-tally) | function | ×2 | ×1 | Count a frequent event: one record per minute, area and name holds the sums. | `perf/recorder.py:309-313` |
| [`COMMIT_LENGTH`](#interface-COMMIT_LENGTH) | constant | ×1 | ×1 |  | `perf/recorder.py:36` |
| [`DIRECTORY_VARIABLE`](#interface-DIRECTORY_VARIABLE) | constant | ×1 | ×4 |  | `perf/recorder.py:32` |
| [`Detail`](#interface-Detail) | constant | ×1 | ×0 |  | `perf/recorder.py:28` |
| [`DetailValue`](#interface-DetailValue) | unknown | ×1 | ×0 |  | `perf/recorder.py` |
| [`PerfRecord`](#interface-PerfRecord) | class | ×1 | ×0 | One line of a raw file. `ms` and `bytes` are sums when `count` is given; `ms` leaves out awaited model time. | `perf/recorder.py:43-56` |
| [`current_trace`](#interface-current_trace) | function | ×1 | ×0 | The trace of the enclosing action, also in a thread `asyncio.to_thread` started. | `perf/recorder.py:355-358` |
| [`measure`](#interface-measure) | function | ×1 | ×0 | Record how long the block takes; what it puts into the yielded dict joins *detail*. | `perf/recorder.py:317-331` |
| [`model_wait`](#interface-model_wait) | function | ×1 | ×0 | `measure` a wait for a model and count it as model time of the enclosing action; *area* starts with `model.`. | `perf/recorder.py:335-339` |
| [`state_dir`](#interface-state_dir) | function | ×1 | ×1 | The app's state folder on this machine, as `config.state_dir` answers it. | `perf/recorder.py:229-232` |
| [`CHECKOUT`](#interface-CHECKOUT) | constant | ×0 | ×0 |  | `perf/recorder.py:33` |
| [`FLUSH_INTERVAL_SECONDS`](#interface-FLUSH_INTERVAL_SECONDS) | constant | ×0 | ×0 |  | `perf/recorder.py:34` |
| [`GIT_TIMEOUT_SECONDS`](#interface-GIT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/recorder.py:37` |
| [`INSTANCE_VARIABLE`](#interface-INSTANCE_VARIABLE) | constant | ×0 | ×0 |  | `perf/recorder.py:31` |
| [`MAX_BUFFERED_RECORDS`](#interface-MAX_BUFFERED_RECORDS) | constant | ×0 | ×0 |  | `perf/recorder.py:35` |
| [`TRACE_PATTERN`](#interface-TRACE_PATTERN) | constant | ×0 | ×0 |  | `perf/recorder.py:38` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `perf/recorder.py:40` |

<a id="interface-record"></a>

**`record`** · `perf/recorder.py:275-306` · function · ×8 files · ×9 uses

```python
def record(
    area: str,
    name: str,
    *,
    ms: float | None = None,
    bytes: int | None = None,
    count: int = 1,
    outcome: Outcome = "ok",
    trace: str | None = None,
    at: datetime | None = None,
    detail: Mapping[str, DetailValue] | None = None,
    is_agent: bool = False,
) -> None
```

Record one event that ended *at*, by default now.

Parameters
----------
trace : str | None
    str -> this trace, left out when it is not a valid one
    None -> the current trace
is_agent : bool
    An agent's browser caused the event: its instance is `agent` in place of `dev` or `production`.

<a id="interface-data_dir"></a>

**`data_dir`** · `perf/recorder.py:235-239` · function · ×6 files · ×11 uses

```python
def data_dir() -> Path
```

The folder all instances of this machine record into.

<a id="interface-start_recording"></a>

**`start_recording`** · `perf/recorder.py:242-258` · function · ×5 files · ×4 uses

```python
def start_recording(process: str, instance: Instance | None = None, checkout: Path | None = None) -> None
```

Record from now on, as *instance* or else the one the environment names; without either recording stays off.

The variable leaves the environment, so that no child process records as this instance. The records carry the commit
of *checkout*, by default the one this code lies in.

<a id="interface-Instance"></a>

**`Instance`** · `perf/recorder.py:26` · constant · ×4 files · ×9 uses

```python
Instance
```

<a id="interface-is_recording"></a>

**`is_recording`** · `perf/recorder.py:271-272` · function · ×3 files · ×2 uses

```python
def is_recording() -> bool
```

<a id="interface-stop_recording"></a>

**`stop_recording`** · `perf/recorder.py:261-268` · function · ×3 files · ×2 uses

```python
def stop_recording() -> None
```

Write what is buffered and stop.

<a id="interface-Action"></a>

**`Action`** · `perf/recorder.py:86-106` · class · ×2 files · ×1 uses

```python
class Action
```

One user action, such as a request: its trace and the time it waited for models.

<a id="interface-Outcome"></a>

**`Outcome`** · `perf/recorder.py:27` · constant · ×2 files · ×2 uses

```python
Outcome
```

<a id="interface-action"></a>

**`action`** · `perf/recorder.py:343-352` · function · ×2 files · ×1 uses

```python
def action(trace: str | None) -> Iterator[Action]
```

Make *trace* the current one for the block, a new one when it is None or invalid.

<a id="interface-tally"></a>

**`tally`** · `perf/recorder.py:309-313` · function · ×2 files · ×1 uses

```python
def tally(area: str, name: str, bytes: int) -> None
```

Count a frequent event: one record per minute, area and name holds the sums.

<a id="interface-COMMIT_LENGTH"></a>

**`COMMIT_LENGTH`** · `perf/recorder.py:36` · constant · ×1 files · ×1 uses

```python
COMMIT_LENGTH
```

<a id="interface-DIRECTORY_VARIABLE"></a>

**`DIRECTORY_VARIABLE`** · `perf/recorder.py:32` · constant · ×1 files · ×4 uses

```python
DIRECTORY_VARIABLE
```

<a id="interface-Detail"></a>

**`Detail`** · `perf/recorder.py:28` · constant · ×1 files · ×0 uses

```python
Detail
```

<a id="interface-DetailValue"></a>

**`DetailValue`** · `perf/recorder.py` · unknown · ×1 files · ×0 uses

<a id="interface-PerfRecord"></a>

**`PerfRecord`** · `perf/recorder.py:43-56` · class · ×1 files · ×0 uses

```python
class PerfRecord(TypedDict)
```

One line of a raw file. `ms` and `bytes` are sums when `count` is given; `ms` leaves out awaited model time.

<a id="interface-current_trace"></a>

**`current_trace`** · `perf/recorder.py:355-358` · function · ×1 files · ×0 uses

```python
def current_trace() -> str | None
```

The trace of the enclosing action, also in a thread `asyncio.to_thread` started.

<a id="interface-measure"></a>

**`measure`** · `perf/recorder.py:317-331` · function · ×1 files · ×0 uses

```python
def measure(area: str, name: str, *, detail: Detail | None = None) -> Iterator[dict[str, str | int | float | bool]]
```

Record how long the block takes; what it puts into the yielded dict joins *detail*.

<a id="interface-model_wait"></a>

**`model_wait`** · `perf/recorder.py:335-339` · function · ×1 files · ×0 uses

```python
def model_wait(area: str, name: str) -> Iterator[None]
```

`measure` a wait for a model and count it as model time of the enclosing action; *area* starts with `model.`.

<a id="interface-state_dir"></a>

**`state_dir`** · `perf/recorder.py:229-232` · function · ×1 files · ×1 uses

```python
def state_dir() -> Path
```

The app's state folder on this machine, as `config.state_dir` answers it.

<a id="interface-CHECKOUT"></a>

**`CHECKOUT`** · `perf/recorder.py:33` · constant · ×0 files · ×0 uses

```python
CHECKOUT
```

<a id="interface-FLUSH_INTERVAL_SECONDS"></a>

**`FLUSH_INTERVAL_SECONDS`** · `perf/recorder.py:34` · constant · ×0 files · ×0 uses

```python
FLUSH_INTERVAL_SECONDS
```

<a id="interface-GIT_TIMEOUT_SECONDS"></a>

**`GIT_TIMEOUT_SECONDS`** · `perf/recorder.py:37` · constant · ×0 files · ×0 uses

```python
GIT_TIMEOUT_SECONDS
```

<a id="interface-INSTANCE_VARIABLE"></a>

**`INSTANCE_VARIABLE`** · `perf/recorder.py:31` · constant · ×0 files · ×0 uses

```python
INSTANCE_VARIABLE
```

<a id="interface-MAX_BUFFERED_RECORDS"></a>

**`MAX_BUFFERED_RECORDS`** · `perf/recorder.py:35` · constant · ×0 files · ×0 uses

```python
MAX_BUFFERED_RECORDS
```

<a id="interface-TRACE_PATTERN"></a>

**`TRACE_PATTERN`** · `perf/recorder.py:38` · constant · ×0 files · ×0 uses

```python
TRACE_PATTERN
```

<a id="interface-log"></a>

**`log`** · `perf/recorder.py:40` · constant · ×0 files · ×0 uses

```python
log
```
