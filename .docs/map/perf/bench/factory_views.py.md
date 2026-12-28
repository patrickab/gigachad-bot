# `perf/bench/factory_views.py`

Measures the first read of what the factory's Plans view and its task board load for a repository.

Consumes:
- The measured backend's `/api/factory/read` and the shared timed reads of `perf.bench.common`

Provides:
- Time and bytes as sent per view, its reads sent at once, and per read alone

Invariants:
- The reads repeat the frontend's factory view declarations and the `foldEnded` its brainstorm reader adds: change them together

Facts:
- It sends no `If-None-Match`, so each answer comes whole
- Bytes are the compressed bytes downloaded

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factory_read`](#interface-factory_read) | function | ×0 | ×0 |  | `perf/bench/factory_views.py:40-41` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/factory_views.py:13-37` |

<a id="interface-factory_read"></a>

**`factory_read`** · `perf/bench/factory_views.py:40-41` · function · ×0 files · ×0 uses

```python
def factory_read(action: str, params: dict[str, str | bool | list[str]]) -> Read
```

<a id="interface-main"></a>

**`main`** · `perf/bench/factory_views.py:13-37` · function · ×0 files · ×0 uses

```python
def main() -> None
```
