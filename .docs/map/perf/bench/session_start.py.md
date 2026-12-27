# `perf/bench/session_start.py`

Measures how long a new session takes until its agent is ready, with and without a spare thread to take over.

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SPARE_WAIT_SECONDS`](#interface-SPARE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/session_start.py:20` |
| [`interrupts_deferred`](#interface-interrupts_deferred) | function | ×0 | ×0 | Hold Ctrl-C and a termination back until the block ended: a request cut off leaves a session of unknown id. | `perf/bench/session_start.py:65-78` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/session_start.py:23-42` |
| [`measure_start`](#interface-measure_start) | function | ×0 | ×0 | Start one session, record its times and delete it; whether it was a spare. | `perf/bench/session_start.py:45-61` |

<a id="interface-SPARE_WAIT_SECONDS"></a>

**`SPARE_WAIT_SECONDS`** · `perf/bench/session_start.py:20` · constant · ×0 files · ×0 uses

```python
SPARE_WAIT_SECONDS
```

<a id="interface-interrupts_deferred"></a>

**`interrupts_deferred`** · `perf/bench/session_start.py:65-78` · function · ×0 files · ×0 uses

```python
def interrupts_deferred() -> Iterator[None]
```

Hold Ctrl-C and a termination back until the block ended: a request cut off leaves a session of unknown id.

<a id="interface-main"></a>

**`main`** · `perf/bench/session_start.py:23-42` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-measure_start"></a>

**`measure_start`** · `perf/bench/session_start.py:45-61` · function · ×0 files · ×0 uses

```python
def measure_start(backend: Backend, folder: Path, results: Results, title: str | None) -> bool
```

Start one session, record its times and delete it; whether it was a spare.
