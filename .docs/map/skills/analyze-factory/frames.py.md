# `skills/analyze-factory/frames.py`

Loads the stored factory records as data frames for the analysis commands of the analyze-factory skill.

The skill's Python blocks run after `from frames import *`, with `skills/analyze-factory` on `PYTHONPATH`, so they share one definition of periods, review outcomes and which runs count.

Consumes:
- The record tables of `perf.factory_records` and the review records and finding outcomes of `perf.review_records`

Provides:
- Frames of waves, tasks, agents, reviews, gate runs and messages, joined to their wave's tag and period
- `periodMerged`, the merged tasks of a period, as the divisor for cost per merged task
- Reviews that a reviewer ran for tasks, waves and workspaces, and each finding with its outcome

Invariants:
- Column and frame names must match the code blocks in the skill's section files and `open-measurements.md`, which use them through a star import

Facts:
- `recent` is waves begun in the last 7 days and `before` the 28 days ahead of them, relative to the time of the run; older waves have a null period
- Gate runs are limited to waves with run facts and plan runs outside waves, as `factory insights` counts them
- Reviews with no wall time are left out of all reviews: approvals carried over without a reviewer
- Importing it reads all tables and changes polars' print settings

## Directory

- [`skills/analyze-factory/`](../analyze-factory.md)

## Imports

- [`perf/factory_records.py`](../../perf/factory_records.py.md)
- [`perf/review_records.py`](../../perf/review_records.py.md)
- [`perf/tool_calls.py`](../../perf/tool_calls.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BEFORE_FROM`](#interface-BEFORE_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:24` |
| [`RECENT_FROM`](#interface-RECENT_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:23` |
| [`agents`](#interface-agents) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:64` |
| [`allReviews`](#interface-allReviews) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:74-86` |
| [`field`](#interface-field) | function | ×0 | ×0 | Read a nested value by its dotted path, for example `figures.input.cacheRead`. | `skills/analyze-factory/frames.py:39-45` |
| [`findings`](#interface-findings) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:100-105` |
| [`gates`](#interface-gates) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:71` |
| [`messages`](#interface-messages) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:66` |
| [`reviews`](#interface-reviews) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:65` |
| [`show_call`](#interface-show_call) | function | ×0 | ×0 | Print a call's arguments, its result and the agent's next message: did it use what it got? | `skills/analyze-factory/frames.py:140-157` |
| [`spread`](#interface-spread) | function | ×0 | ×0 | Pick `count` calls per tool at even steps of their cost, the cheapest and the dearest included. | `skills/analyze-factory/frames.py:122-131` |
| [`tasks`](#interface-tasks) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:63` |
| [`toolCallTexts`](#interface-toolCallTexts) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:119` |
| [`toolCalls`](#interface-toolCalls) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:108-118` |
| [`waves`](#interface-waves) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:52-60` |

<a id="interface-BEFORE_FROM"></a>

**`BEFORE_FROM`** · `skills/analyze-factory/frames.py:24` · constant · ×0 files · ×0 uses

```python
BEFORE_FROM
```

<a id="interface-RECENT_FROM"></a>

**`RECENT_FROM`** · `skills/analyze-factory/frames.py:23` · constant · ×0 files · ×0 uses

```python
RECENT_FROM
```

<a id="interface-agents"></a>

**`agents`** · `skills/analyze-factory/frames.py:64` · constant · ×0 files · ×0 uses

```python
agents
```

<a id="interface-allReviews"></a>

**`allReviews`** · `skills/analyze-factory/frames.py:74-86` · constant · ×0 files · ×0 uses

```python
allReviews
```

<a id="interface-field"></a>

**`field`** · `skills/analyze-factory/frames.py:39-45` · function · ×0 files · ×0 uses

```python
def field(path: str) -> pl.Expr
```

Read a nested value by its dotted path, for example `figures.input.cacheRead`.

<a id="interface-findings"></a>

**`findings`** · `skills/analyze-factory/frames.py:100-105` · constant · ×0 files · ×0 uses

```python
findings
```

<a id="interface-gates"></a>

**`gates`** · `skills/analyze-factory/frames.py:71` · constant · ×0 files · ×0 uses

```python
gates
```

<a id="interface-messages"></a>

**`messages`** · `skills/analyze-factory/frames.py:66` · constant · ×0 files · ×0 uses

```python
messages
```

<a id="interface-reviews"></a>

**`reviews`** · `skills/analyze-factory/frames.py:65` · constant · ×0 files · ×0 uses

```python
reviews
```

<a id="interface-show_call"></a>

**`show_call`** · `skills/analyze-factory/frames.py:140-157` · function · ×0 files · ×0 uses

```python
def show_call(session: str, call: str, max_characters: int = 3_000) -> None
```

Print a call's arguments, its result and the agent's next message: did it use what it got?

<a id="interface-spread"></a>

**`spread`** · `skills/analyze-factory/frames.py:122-131` · function · ×0 files · ×0 uses

```python
def spread(calls: pl.LazyFrame, count: int) -> pl.DataFrame
```

Pick `count` calls per tool at even steps of their cost, the cheapest and the dearest included.

<a id="interface-tasks"></a>

**`tasks`** · `skills/analyze-factory/frames.py:63` · constant · ×0 files · ×0 uses

```python
tasks
```

<a id="interface-toolCallTexts"></a>

**`toolCallTexts`** · `skills/analyze-factory/frames.py:119` · constant · ×0 files · ×0 uses

```python
toolCallTexts
```

<a id="interface-toolCalls"></a>

**`toolCalls`** · `skills/analyze-factory/frames.py:108-118` · constant · ×0 files · ×0 uses

```python
toolCalls
```

<a id="interface-waves"></a>

**`waves`** · `skills/analyze-factory/frames.py:52-60` · constant · ×0 files · ×0 uses

```python
waves
```
