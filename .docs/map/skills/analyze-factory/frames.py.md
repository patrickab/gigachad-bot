# `skills/analyze-factory/frames.py`

The stored factory records as polars frames for the commands of the skill analyze-factory.

## Directory

- [`skills/analyze-factory/`](../analyze-factory.md)

## Imports

- [`perf/factory_records.py`](../../perf/factory_records.py.md)
- [`perf/review_records.py`](../../perf/review_records.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BEFORE_FROM`](#interface-BEFORE_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:17` |
| [`RECENT_FROM`](#interface-RECENT_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:16` |
| [`agents`](#interface-agents) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:57` |
| [`allReviews`](#interface-allReviews) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:66-78` |
| [`field`](#interface-field) | function | ×0 | ×0 | Read a nested value by its dotted path, for example `figures.input.cacheRead`. | `skills/analyze-factory/frames.py:32-38` |
| [`findings`](#interface-findings) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:92-97` |
| [`gates`](#interface-gates) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:63` |
| [`reviews`](#interface-reviews) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:58` |
| [`tasks`](#interface-tasks) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:56` |
| [`waves`](#interface-waves) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:45-53` |

<a id="interface-BEFORE_FROM"></a>

**`BEFORE_FROM`** · `skills/analyze-factory/frames.py:17` · constant · ×0 files · ×0 uses

```python
BEFORE_FROM
```

<a id="interface-RECENT_FROM"></a>

**`RECENT_FROM`** · `skills/analyze-factory/frames.py:16` · constant · ×0 files · ×0 uses

```python
RECENT_FROM
```

<a id="interface-agents"></a>

**`agents`** · `skills/analyze-factory/frames.py:57` · constant · ×0 files · ×0 uses

```python
agents
```

<a id="interface-allReviews"></a>

**`allReviews`** · `skills/analyze-factory/frames.py:66-78` · constant · ×0 files · ×0 uses

```python
allReviews
```

<a id="interface-field"></a>

**`field`** · `skills/analyze-factory/frames.py:32-38` · function · ×0 files · ×0 uses

```python
def field(path: str) -> pl.Expr
```

Read a nested value by its dotted path, for example `figures.input.cacheRead`.

<a id="interface-findings"></a>

**`findings`** · `skills/analyze-factory/frames.py:92-97` · constant · ×0 files · ×0 uses

```python
findings
```

<a id="interface-gates"></a>

**`gates`** · `skills/analyze-factory/frames.py:63` · constant · ×0 files · ×0 uses

```python
gates
```

<a id="interface-reviews"></a>

**`reviews`** · `skills/analyze-factory/frames.py:58` · constant · ×0 files · ×0 uses

```python
reviews
```

<a id="interface-tasks"></a>

**`tasks`** · `skills/analyze-factory/frames.py:56` · constant · ×0 files · ×0 uses

```python
tasks
```

<a id="interface-waves"></a>

**`waves`** · `skills/analyze-factory/frames.py:45-53` · constant · ×0 files · ×0 uses

```python
waves
```
