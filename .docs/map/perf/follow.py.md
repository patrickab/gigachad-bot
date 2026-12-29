# `perf/follow.py`

Command that follows one performance figure over days or weeks and names the commits where it jumped.
Entry: `uv run python -m perf.follow --area A --name N`

It answers when a figure of one area and name got better or worse, and which new commits explain it.

Consumes:
- Daily performance summaries, also of days whose detail records are gone

Provides:
- A table of the figure per day or week with its change, event count and jump remarks

Facts:
- A jump is a factor of 1.3 either way; percentiles need 5 events in both periods, sums need both periods complete
- A percentile over several summaries is their count-weighted mean, so it only approximates the real one
- Ranges over 31 days default to weeks, and the start moves back to Monday
- `--area` and `--name` are exact matches; previews and agents' browsers are left out unless `--instance` names them

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/report_parts.py`](report_parts.py.md)
- [`perf/store.py`](store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEFAULT_DAYS`](#interface-DEFAULT_DAYS) | constant | ×0 | ×0 |  | `perf/follow.py:28` |
| [`FORMATS`](#interface-FORMATS) | constant | ×0 | ×0 |  | `perf/follow.py:35-43` |
| [`JUMP_FACTOR`](#interface-JUMP_FACTOR) | constant | ×0 | ×0 |  | `perf/follow.py:30` |
| [`MAX_COMMITS_NAMED`](#interface-MAX_COMMITS_NAMED) | constant | ×0 | ×0 |  | `perf/follow.py:31` |
| [`MAX_DAYS_SHOWN_SINGLY`](#interface-MAX_DAYS_SHOWN_SINGLY) | constant | ×0 | ×0 |  | `perf/follow.py:29` |
| [`PERCENTILES`](#interface-PERCENTILES) | constant | ×0 | ×0 |  | `perf/follow.py:33` |
| [`Period`](#interface-Period) | class | ×0 | ×0 | The figure on one day or in one week, which `summaries` make up. | `perf/follow.py:47-57` |
| [`SUMS`](#interface-SUMS) | constant | ×0 | ×0 |  | `perf/follow.py:34` |
| [`Step`](#interface-Step) | class | ×0 | ×0 | A period beside the one before it. `jump_commits`: None without a jump, empty when no new commit explains it. | `perf/follow.py:61-66` |
| [`follow_figure`](#interface-follow_figure) | function | ×0 | ×0 | Reduce the summaries of one area and name to the figure per day or week that has any, and find its jumps. | `perf/follow.py:84-98` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/follow.py:69-81` |

<a id="interface-DEFAULT_DAYS"></a>

**`DEFAULT_DAYS`** · `perf/follow.py:28` · constant · ×0 files · ×0 uses

```python
DEFAULT_DAYS
```

<a id="interface-FORMATS"></a>

**`FORMATS`** · `perf/follow.py:35-43` · constant · ×0 files · ×0 uses

```python
FORMATS: dict[str, Callable[[float | None], str]]
```

<a id="interface-JUMP_FACTOR"></a>

**`JUMP_FACTOR`** · `perf/follow.py:30` · constant · ×0 files · ×0 uses

```python
JUMP_FACTOR
```

<a id="interface-MAX_COMMITS_NAMED"></a>

**`MAX_COMMITS_NAMED`** · `perf/follow.py:31` · constant · ×0 files · ×0 uses

```python
MAX_COMMITS_NAMED
```

<a id="interface-MAX_DAYS_SHOWN_SINGLY"></a>

**`MAX_DAYS_SHOWN_SINGLY`** · `perf/follow.py:29` · constant · ×0 files · ×0 uses

```python
MAX_DAYS_SHOWN_SINGLY
```

<a id="interface-PERCENTILES"></a>

**`PERCENTILES`** · `perf/follow.py:33` · constant · ×0 files · ×0 uses

```python
PERCENTILES
```

<a id="interface-Period"></a>

**`Period`** · `perf/follow.py:47-57` · class · ×0 files · ×0 uses

```python
class Period
```

The figure on one day or in one week, which `summaries` make up.

`is_complete` is False when it is not over, reaches beyond the range, or records began only within it.

<a id="interface-SUMS"></a>

**`SUMS`** · `perf/follow.py:34` · constant · ×0 files · ×0 uses

```python
SUMS
```

<a id="interface-Step"></a>

**`Step`** · `perf/follow.py:61-66` · class · ×0 files · ×0 uses

```python
class Step
```

A period beside the one before it. `jump_commits`: None without a jump, empty when no new commit explains it.

<a id="interface-follow_figure"></a>

**`follow_figure`** · `perf/follow.py:84-98` · function · ×0 files · ×0 uses

```python
def follow_figure(summaries: pl.DataFrame, figure: str, *, by_week: bool, end: date) -> list[Step]
```

Reduce the summaries of one area and name to the figure per day or week that has any, and find its jumps.

<a id="interface-main"></a>

**`main`** · `perf/follow.py:69-81` · function · ×0 files · ×0 uses

```python
def main(arguments: Sequence[str] | None = None) -> None
```
