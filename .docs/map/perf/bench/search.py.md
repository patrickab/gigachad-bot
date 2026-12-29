# `perf/bench/search.py`

Benchmark of the search over all sessions, for words that many, few and no sessions hold.
Entry: `python -m perf.bench.search`

Consumes:
- The backend's thread list and `/api/threads/search`

Provides:
- Records `bench.search` with time, bytes and match and session counts, and a printed table

Facts:
- The word without matches is random: a fixed text would be found in sessions that read this file
- It changes nothing in the app; the first run of a word is the slow one

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/search.py:12-27` |

<a id="interface-main"></a>

**`main`** · `perf/bench/search.py:12-27` · function · ×0 files · ×0 uses

```python
def main() -> None
```
