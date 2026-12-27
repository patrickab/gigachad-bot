# `perf/bench/session_start.py`

Benchmarks how long a new agent session takes until it is ready, with and without a spare thread to take over.

Consumes:
- A running backend's thread routes: create, list commands (which needs the running agent) and delete
- The shared benchmark helpers, which store the results as `bench.session_start` performance records

Provides:
- Per round one `without_spare` or `with_spare` time until the command list answers, with the time of the create request alone

Facts:
- Each round starts a titled session first, which the backend never serves from a spare, then an untitled one; the variant is decided by whether the thread was created before it was asked for
- So `without_spare` holds titled starts unless an untitled one found no spare: `detail.titled` tells them apart
- It sends no branch, model or agent, so its spare belongs to another start place than the one of a launcher that sends a branch or model
- The delete of the measured session is not part of the time, but the record is written after it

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
