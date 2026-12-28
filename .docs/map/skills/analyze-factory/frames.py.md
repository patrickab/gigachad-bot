# `skills/analyze-factory/frames.py`

The stored factory records as polars frames for the commands of the skill analyze-factory.

## Directory

- [`skills/analyze-factory/`](../analyze-factory.md)

## Imports

- [`perf/factory_records.py`](../../perf/factory_records.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BEFORE_FROM`](#interface-BEFORE_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:14` |
| [`RECENT_FROM`](#interface-RECENT_FROM) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:13` |
| [`agents`](#interface-agents) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:54` |
| [`field`](#interface-field) | function | ×0 | ×0 | Read a nested value by its dotted path, for example `figures.input.cacheRead`. | `skills/analyze-factory/frames.py:29-35` |
| [`gates`](#interface-gates) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:60` |
| [`reviews`](#interface-reviews) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:55` |
| [`tasks`](#interface-tasks) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:53` |
| [`waves`](#interface-waves) | constant | ×0 | ×0 |  | `skills/analyze-factory/frames.py:42-50` |

<a id="interface-BEFORE_FROM"></a>

**`BEFORE_FROM`** · `skills/analyze-factory/frames.py:14` · constant · ×0 files · ×0 uses

```python
BEFORE_FROM
```

<a id="interface-RECENT_FROM"></a>

**`RECENT_FROM`** · `skills/analyze-factory/frames.py:13` · constant · ×0 files · ×0 uses

```python
RECENT_FROM
```

<a id="interface-agents"></a>

**`agents`** · `skills/analyze-factory/frames.py:54` · constant · ×0 files · ×0 uses

```python
agents
```

<a id="interface-field"></a>

**`field`** · `skills/analyze-factory/frames.py:29-35` · function · ×0 files · ×0 uses

```python
def field(path: str) -> pl.Expr
```

Read a nested value by its dotted path, for example `figures.input.cacheRead`.

<a id="interface-gates"></a>

**`gates`** · `skills/analyze-factory/frames.py:60` · constant · ×0 files · ×0 uses

```python
gates
```

<a id="interface-reviews"></a>

**`reviews`** · `skills/analyze-factory/frames.py:55` · constant · ×0 files · ×0 uses

```python
reviews
```

<a id="interface-tasks"></a>

**`tasks`** · `skills/analyze-factory/frames.py:53` · constant · ×0 files · ×0 uses

```python
tasks
```

<a id="interface-waves"></a>

**`waves`** · `skills/analyze-factory/frames.py:42-50` · constant · ×0 files · ×0 uses

```python
waves
```
