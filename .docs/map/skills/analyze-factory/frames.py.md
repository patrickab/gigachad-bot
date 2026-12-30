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
| [`BEFORE_FROM`](#interface-BEFORE_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:20` |
| [`RECENT_FROM`](#interface-RECENT_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:19` |
| [`agents`](#interface-agents) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:60` |
| [`allReviews`](#interface-allReviews) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:70-82` |
| [`field`](#interface-field) | function | ×0 | ×0 | Read a nested value by its dotted path, for example `figures.input.cacheRead`. | `skills/analyze-factory/frames.py:35-41` |
| [`findings`](#interface-findings) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:96-101` |
| [`gates`](#interface-gates) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:67` |
| [`messages`](#interface-messages) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:62` |
| [`reviews`](#interface-reviews) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:61` |
| [`tasks`](#interface-tasks) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:59` |
| [`toolCallTexts`](#interface-toolCallTexts) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:115` |
| [`toolCalls`](#interface-toolCalls) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:104-114` |
| [`waves`](#interface-waves) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:48-56` |

<a id="interface-BEFORE_FROM"></a>

**`BEFORE_FROM`** · `skills/analyze-factory/frames.py:20` · constant · ×0 files · ×0 uses

```python
BEFORE_FROM
```

<a id="interface-RECENT_FROM"></a>

**`RECENT_FROM`** · `skills/analyze-factory/frames.py:19` · constant · ×0 files · ×0 uses

```python
RECENT_FROM
```

<a id="interface-agents"></a>

**`agents`** · `skills/analyze-factory/frames.py:60` · constant · ×0 files · ×0 uses

```python
agents
```

<a id="interface-allReviews"></a>

**`allReviews`** · `skills/analyze-factory/frames.py:70-82` · constant · ×0 files · ×0 uses

```python
allReviews
```

<a id="interface-field"></a>

**`field`** · `skills/analyze-factory/frames.py:35-41` · function · ×0 files · ×0 uses

```python
def field(path: str) -> pl.Expr
```

Read a nested value by its dotted path, for example `figures.input.cacheRead`.

<a id="interface-findings"></a>

**`findings`** · `skills/analyze-factory/frames.py:96-101` · constant · ×0 files · ×0 uses

```python
findings
```

<a id="interface-gates"></a>

**`gates`** · `skills/analyze-factory/frames.py:67` · constant · ×0 files · ×0 uses

```python
gates
```

<a id="interface-messages"></a>

**`messages`** · `skills/analyze-factory/frames.py:62` · constant · ×0 files · ×0 uses

```python
messages
```

<a id="interface-reviews"></a>

**`reviews`** · `skills/analyze-factory/frames.py:61` · constant · ×0 files · ×0 uses

```python
reviews
```

<a id="interface-tasks"></a>

**`tasks`** · `skills/analyze-factory/frames.py:59` · constant · ×0 files · ×0 uses

```python
tasks
```

<a id="interface-toolCallTexts"></a>

**`toolCallTexts`** · `skills/analyze-factory/frames.py:115` · constant · ×0 files · ×0 uses

```python
toolCallTexts
```

<a id="interface-toolCalls"></a>

**`toolCalls`** · `skills/analyze-factory/frames.py:104-114` · constant · ×0 files · ×0 uses

```python
toolCalls
```

<a id="interface-waves"></a>

**`waves`** · `skills/analyze-factory/frames.py:48-56` · constant · ×0 files · ×0 uses

```python
waves
```
