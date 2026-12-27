# `perf/bench/open_session.py`

Measures opening a long session: the reads that must be answered before its conversation shows.

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)

## Imported by

- [`perf/bench/page.py`](page.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SESSIONS_FOLDER`](#interface-SESSIONS_FOLDER) | constant | ×1 | ×1 |  | `perf/bench/open_session.py:16` |
| [`longest_thread`](#interface-longest_thread) | function | ×0 | ×0 |  | `perf/bench/open_session.py:42-52` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/bench/open_session.py:19-32` |
| [`opening_reads`](#interface-opening_reads) | function | ×0 | ×0 | The transcript first, then what is read beside it. | `perf/bench/open_session.py:35-39` |

<a id="interface-SESSIONS_FOLDER"></a>

**`SESSIONS_FOLDER`** · `perf/bench/open_session.py:16` · constant · ×1 files · ×1 uses

```python
SESSIONS_FOLDER
```

<a id="interface-longest_thread"></a>

**`longest_thread`** · `perf/bench/open_session.py:42-52` · function · ×0 files · ×0 uses

```python
def longest_thread(parser: argparse.ArgumentParser, backend: Backend) -> str
```

<a id="interface-main"></a>

**`main`** · `perf/bench/open_session.py:19-32` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-opening_reads"></a>

**`opening_reads`** · `perf/bench/open_session.py:35-39` · function · ×0 files · ×0 uses

```python
def opening_reads(thread_id: str, range_params: dict[str, str]) -> list[Read]
```

The transcript first, then what is read beside it.
