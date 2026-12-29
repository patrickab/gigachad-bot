# `perf/bench/bundle_size.py`

Benchmark of how many script bytes each page of the built web frontend loads at first.
Entry: `python -m perf.bench.bundle_size`

It reads an existing static build and builds nothing; no backend is involved.

Consumes:
- The static build in `src/frontend/out` of a checkout

Provides:
- Records `bench.bundle_size` per page as instance `dev`, and a printed table with p50 and p95

Invariants:
- A build older than the checkout's commit is refused, or with `--allow-old` only printed and not recorded

Facts:
- Only scripts named in a page's HTML count: later loads and `nomodule` polyfills are not in it
- Age is judged by the modification time of `index.html`

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)
- [`perf/recorder.py`](../recorder.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BUILD_FOLDER`](#interface-BUILD_FOLDER) | constant | ×0 | ×0 |  | `perf/bench/bundle_size.py:21` |
| [`ScriptSources`](#interface-ScriptSources) | class | ×0 | ×0 | Collects the scripts of a page that a modern browser loads, each once. | `perf/bench/bundle_size.py:24-35` |
| [`commit_timestamp_seconds`](#interface-commit_timestamp_seconds) | function | ×0 | ×0 |  | `perf/bench/bundle_size.py:80-82` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/bundle_size.py:38-54` |
| [`measure_pages`](#interface-measure_pages) | function | ×0 | ×0 |  | `perf/bench/bundle_size.py:57-71` |
| [`script_sources`](#interface-script_sources) | function | ×0 | ×0 |  | `perf/bench/bundle_size.py:74-77` |

<a id="interface-BUILD_FOLDER"></a>

**`BUILD_FOLDER`** · `perf/bench/bundle_size.py:21` · constant · ×0 files · ×0 uses

```python
BUILD_FOLDER
```

<a id="interface-ScriptSources"></a>

**`ScriptSources`** · `perf/bench/bundle_size.py:24-35` · class · ×0 files · ×0 uses

```python
class ScriptSources(HTMLParser)
```

Collects the scripts of a page that a modern browser loads, each once.

<a id="interface-commit_timestamp_seconds"></a>

**`commit_timestamp_seconds`** · `perf/bench/bundle_size.py:80-82` · function · ×0 files · ×0 uses

```python
def commit_timestamp_seconds(checkout: Path) -> int
```

<a id="interface-main"></a>

**`main`** · `perf/bench/bundle_size.py:38-54` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-measure_pages"></a>

**`measure_pages`** · `perf/bench/bundle_size.py:57-71` · function · ×0 files · ×0 uses

```python
def measure_pages(build: Path) -> None
```

<a id="interface-script_sources"></a>

**`script_sources`** · `perf/bench/bundle_size.py:74-77` · function · ×0 files · ×0 uses

```python
def script_sources(page: Path) -> set[str]
```
