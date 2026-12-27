# `perf/bench/common.py`

What the benchmarks share: which backend they measure, timed reads of it, and their results as records and a table.

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/recorder.py`](../recorder.py.md)

## Imported by

- [`perf/bench/bundle_size.py`](bundle_size.py.md)
- [`perf/bench/factory_views.py`](factory_views.py.md)
- [`perf/bench/open_session.py`](open_session.py.md)
- [`perf/bench/page.py`](page.py.md)
- [`perf/bench/search.py`](search.py.md)
- [`perf/bench/session_start.py`](session_start.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`backend_parser`](#interface-backend_parser) | function | ×5 | ×5 | The arguments every benchmark over HTTP takes; it adds its own and hands the parser to `measured_backend`. | `perf/bench/common.py:137-144` |
| [`measured_backend`](#interface-measured_backend) | function | ×5 | ×5 | The backend *arguments* name, with recording started for it. | `perf/bench/common.py:147-160` |
| [`Results`](#interface-Results) | class | ×4 | ×5 | The measurements of one benchmark: each is recorded at once, `print_table` shows them together. | `perf/bench/common.py:91-115` |
| [`Backend`](#interface-Backend) | class | ×3 | ×12 | The measured backend. | `perf/bench/common.py:48-82` |
| [`Read`](#interface-Read) | class | ×3 | ×9 | A GET of the backend's API. | `perf/bench/common.py:32-36` |
| [`main_checkout`](#interface-main_checkout) | function | ×3 | ×4 | This repository's main checkout, also when the benchmark runs in one of its worktrees. | `perf/bench/common.py:163-166` |
| [`percentile`](#interface-percentile) | function | ×2 | ×2 | The value *percent* of *values* lie below, interpolated between the two nearest. | `perf/bench/common.py:118-122` |
| [`REPOSITORY`](#interface-REPOSITORY) | constant | ×1 | ×1 |  | `perf/bench/common.py:26` |
| [`default_page_url`](#interface-default_page_url) | function | ×1 | ×1 | Where the instance serves its page: production's backend does it itself. | `perf/bench/common.py:169-171` |
| [`milliseconds_since`](#interface-milliseconds_since) | function | ×1 | ×2 |  | `perf/bench/common.py:125-126` |
| [`ADDRESS_SECTIONS`](#interface-ADDRESS_SECTIONS) | constant | ×0 | ×0 |  | `perf/bench/common.py:27` |
| [`REQUEST_TIMEOUT_SECONDS`](#interface-REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `perf/bench/common.py:28` |
| [`TimedAnswers`](#interface-TimedAnswers) | class | ×0 | ×0 | What reads sent at the same time took until the last one was answered, and their bytes as sent. | `perf/bench/common.py:40-45` |
| [`positive_integer`](#interface-positive_integer) | function | ×0 | ×0 | An argparse type. | `perf/bench/common.py:129-134` |

<a id="interface-backend_parser"></a>

**`backend_parser`** · `perf/bench/common.py:137-144` · function · ×5 files · ×5 uses

```python
def backend_parser(description: str | None, *, runs: int) -> argparse.ArgumentParser
```

The arguments every benchmark over HTTP takes; it adds its own and hands the parser to `measured_backend`.

<a id="interface-measured_backend"></a>

**`measured_backend`** · `perf/bench/common.py:147-160` · function · ×5 files · ×5 uses

```python
def measured_backend(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> Backend
```

The backend *arguments* name, with recording started for it.

<a id="interface-Results"></a>

**`Results`** · `perf/bench/common.py:91-115` · class · ×4 files · ×5 uses

```python
class Results
```

The measurements of one benchmark: each is recorded at once, `print_table` shows them together.

<a id="interface-Backend"></a>

**`Backend`** · `perf/bench/common.py:48-82` · class · ×3 files · ×12 uses

```python
class Backend
```

The measured backend.

<a id="interface-Read"></a>

**`Read`** · `perf/bench/common.py:32-36` · class · ×3 files · ×9 uses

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

**`percentile`** · `perf/bench/common.py:118-122` · function · ×2 files · ×2 uses

```python
def percentile(values: Sequence[float], percent: int) -> float
```

The value *percent* of *values* lie below, interpolated between the two nearest.

<a id="interface-REPOSITORY"></a>

**`REPOSITORY`** · `perf/bench/common.py:26` · constant · ×1 files · ×1 uses

```python
REPOSITORY
```

<a id="interface-default_page_url"></a>

**`default_page_url`** · `perf/bench/common.py:169-171` · function · ×1 files · ×1 uses

```python
def default_page_url(instance: Instance) -> str
```

Where the instance serves its page: production's backend does it itself.

<a id="interface-milliseconds_since"></a>

**`milliseconds_since`** · `perf/bench/common.py:125-126` · function · ×1 files · ×2 uses

```python
def milliseconds_since(started: float) -> float
```

<a id="interface-ADDRESS_SECTIONS"></a>

**`ADDRESS_SECTIONS`** · `perf/bench/common.py:27` · constant · ×0 files · ×0 uses

```python
ADDRESS_SECTIONS: Mapping[Instance, str]
```

<a id="interface-REQUEST_TIMEOUT_SECONDS"></a>

**`REQUEST_TIMEOUT_SECONDS`** · `perf/bench/common.py:28` · constant · ×0 files · ×0 uses

```python
REQUEST_TIMEOUT_SECONDS
```

<a id="interface-TimedAnswers"></a>

**`TimedAnswers`** · `perf/bench/common.py:40-45` · class · ×0 files · ×0 uses

```python
class TimedAnswers
```

What reads sent at the same time took until the last one was answered, and their bytes as sent.

<a id="interface-positive_integer"></a>

**`positive_integer`** · `perf/bench/common.py:129-134` · function · ×0 files · ×0 uses

```python
def positive_integer(text: str) -> int
```

An argparse type.
