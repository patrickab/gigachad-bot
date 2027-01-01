# `perf/bench/common.py`

Shared base of the benchmarks: finds the backend to measure, times requests and records and prints results.

Consumes:
- Backend addresses in `deploy/addresses.json`
- The listening process of a port, found with `ss` and `/proc`, for its checkout and environment

Provides:
- The common arguments (instance, backend address, checkout, runs) and a timed client of the backend
- Results recorded under `bench.<name>` and shown with p50, p95 and the first run
- The backend the arguments name, with recording started under its checkout or, for a benchmark that picks the commit itself, without

Invariants:
- A failed request ends the benchmark, so no table mixes failures into its times

Facts:
- `measured_backend` records under the commit of the measured backend's checkout, not of the benchmark's; after `chosen_backend` the caller has to start recording itself
- A preview has no fixed address and needs `--backend`; `--backend` needs `--instance`
- The first run has a column of its own, since it often finds nothing cached

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/recorder.py`](../recorder.py.md)

## Imported by

- [`perf/bench/bundle_size.py`](bundle_size.py.md)
- [`perf/bench/canvas.py`](canvas.py.md)
- [`perf/bench/factory_views.py`](factory_views.py.md)
- [`perf/bench/open_session.py`](open_session.py.md)
- [`perf/bench/page.py`](page.py.md)
- [`perf/bench/search.py`](search.py.md)
- [`perf/bench/session_start.py`](session_start.py.md)
- [`perf/bench/static_builds.py`](static_builds.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`backend_parser`](#interface-backend_parser) | function | ×6 | ×6 | The arguments every benchmark over HTTP takes; it adds its own and hands the parser to `measured_backend`. | `perf/bench/common.py:131-138` |
| [`Backend`](#interface-Backend) | class | ×4 | ×20 |  | `perf/bench/common.py:45-77` |
| [`Results`](#interface-Results) | class | ×4 | ×5 | The measurements of one benchmark: each is recorded at once, `print_table` shows them together. | `perf/bench/common.py:86-110` |
| [`measured_backend`](#interface-measured_backend) | function | ×4 | ×4 | The backend *arguments* name, with recording started for it. | `perf/bench/common.py:141-145` |
| [`Read`](#interface-Read) | class | ×3 | ×9 | A GET of the backend's API. | `perf/bench/common.py:29-33` |
| [`main_checkout`](#interface-main_checkout) | function | ×3 | ×4 | This repository's main checkout, also when the benchmark runs in one of its worktrees. | `perf/bench/common.py:163-166` |
| [`percentile`](#interface-percentile) | function | ×3 | ×10 | The value *percent* of *values* lie below, interpolated between the two nearest. | `perf/bench/common.py:113-117` |
| [`REPOSITORY`](#interface-REPOSITORY) | constant | ×2 | ×3 |  | `perf/bench/common.py:23` |
| [`chosen_backend`](#interface-chosen_backend) | function | ×2 | ×2 | The backend *arguments* name; the caller decides under which commit its results are recorded. | `perf/bench/common.py:148-160` |
| [`default_page_url`](#interface-default_page_url) | function | ×1 | ×1 |  | `perf/bench/common.py:169-171` |
| [`milliseconds_since`](#interface-milliseconds_since) | function | ×1 | ×2 |  | `perf/bench/common.py:120-121` |
| [`positive_integer`](#interface-positive_integer) | function | ×1 | ×2 |  | `perf/bench/common.py:124-128` |
| [`ADDRESS_SECTIONS`](#interface-ADDRESS_SECTIONS) | constant | ×0 | ×0 |  | `perf/bench/common.py:24` |
| [`REQUEST_TIMEOUT_SECONDS`](#interface-REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/common.py:25` |
| [`TimedAnswers`](#interface-TimedAnswers) | class | ×0 | ×0 | What reads sent at the same time took until the last one was answered, and their bytes as sent. | `perf/bench/common.py:37-42` |

<a id="interface-backend_parser"></a>

**`backend_parser`** · `perf/bench/common.py:131-138` · function · ×6 files · ×6 uses

```python
def backend_parser(description: str | None, *, runs: int) -> argparse.ArgumentParser
```

The arguments every benchmark over HTTP takes; it adds its own and hands the parser to `measured_backend`.

<a id="interface-Backend"></a>

**`Backend`** · `perf/bench/common.py:45-77` · class · ×4 files · ×20 uses

```python
class Backend
```

<a id="interface-Results"></a>

**`Results`** · `perf/bench/common.py:86-110` · class · ×4 files · ×5 uses

```python
class Results
```

The measurements of one benchmark: each is recorded at once, `print_table` shows them together.

<a id="interface-measured_backend"></a>

**`measured_backend`** · `perf/bench/common.py:141-145` · function · ×4 files · ×4 uses

```python
def measured_backend(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> Backend
```

The backend *arguments* name, with recording started for it.

<a id="interface-Read"></a>

**`Read`** · `perf/bench/common.py:29-33` · class · ×3 files · ×9 uses

```python
class Read
```

A GET of the backend's API.

<a id="interface-main_checkout"></a>

**`main_checkout`** · `perf/bench/common.py:163-166` · function · ×3 files · ×4 uses

```python
def main_checkout() -> Path
```

This repository's main checkout, also when the benchmark runs in one of its worktrees.

<a id="interface-percentile"></a>

**`percentile`** · `perf/bench/common.py:113-117` · function · ×3 files · ×10 uses

```python
def percentile(values: Sequence[float], percent: int) -> float
```

The value *percent* of *values* lie below, interpolated between the two nearest.

<a id="interface-REPOSITORY"></a>

**`REPOSITORY`** · `perf/bench/common.py:23` · constant · ×2 files · ×3 uses

```python
REPOSITORY
```

<a id="interface-chosen_backend"></a>

**`chosen_backend`** · `perf/bench/common.py:148-160` · function · ×2 files · ×2 uses

```python
def chosen_backend(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> Backend
```

The backend *arguments* name; the caller decides under which commit its results are recorded.

<a id="interface-default_page_url"></a>

**`default_page_url`** · `perf/bench/common.py:169-171` · function · ×1 files · ×1 uses

```python
def default_page_url(instance: Instance) -> str
```

<a id="interface-milliseconds_since"></a>

**`milliseconds_since`** · `perf/bench/common.py:120-121` · function · ×1 files · ×2 uses

```python
def milliseconds_since(started: float) -> float
```

<a id="interface-positive_integer"></a>

**`positive_integer`** · `perf/bench/common.py:124-128` · function · ×1 files · ×2 uses

```python
def positive_integer(text: str) -> int
```

<a id="interface-ADDRESS_SECTIONS"></a>

**`ADDRESS_SECTIONS`** · `perf/bench/common.py:24` · constant · ×0 files · ×0 uses

```python
ADDRESS_SECTIONS: Mapping[Instance, str]
```

<a id="interface-REQUEST_TIMEOUT_SECONDS"></a>

**`REQUEST_TIMEOUT_SECONDS`** · `perf/bench/common.py:25` · constant · ×0 files · ×0 uses

```python
REQUEST_TIMEOUT_SECONDS
```

<a id="interface-TimedAnswers"></a>

**`TimedAnswers`** · `perf/bench/common.py:37-42` · class · ×0 files · ×0 uses

```python
class TimedAnswers
```

What reads sent at the same time took until the last one was answered, and their bytes as sent.
