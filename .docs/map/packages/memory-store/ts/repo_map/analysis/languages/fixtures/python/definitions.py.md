# `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py`

?

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/`](../python.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LIMIT`](#interface-LIMIT) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:4` |
| [`NAME`](#interface-NAME) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:6` |
| [`RATE`](#interface-RATE) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:5` |
| [`Store`](#interface-Store) | class | ×0 | ×0 | Holds things. | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:24-27` |
| [`fetch`](#interface-fetch) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:17-21` |
| [`plain`](#interface-plain) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:30` |
| [`run`](#interface-run) | function | ×0 | ×0 | Run it. | `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:9-14` |

<a id="interface-LIMIT"></a>

**`LIMIT`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:4` · constant · ×0 files · ×0 uses

```python
LIMIT
```

<a id="interface-NAME"></a>

**`NAME`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:6` · constant · ×0 files · ×0 uses

```python
NAME: str
```

<a id="interface-RATE"></a>

**`RATE`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:5` · constant · ×0 files · ×0 uses

```python
RATE: float
```

<a id="interface-Store"></a>

**`Store`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:24-27` · class · ×0 files · ×0 uses

```python
class Store(Base)
```

Holds things.

<a id="interface-fetch"></a>

**`fetch`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:17-21` · function · ×0 files · ×0 uses

```python
async def fetch(
    url: str,
    retries: int = 3,
) -> dict[str, int]
```

<a id="interface-plain"></a>

**`plain`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:30` · function · ×0 files · ×0 uses

```python
def plain()
```

<a id="interface-run"></a>

**`run`** · `packages/memory-store/ts/repo_map/analysis/languages/fixtures/python/definitions.py:9-14` · function · ×0 files · ×0 uses

```python
def run(times: int) -> None
```

Run it.

More.
