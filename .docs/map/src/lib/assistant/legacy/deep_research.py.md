# `src/lib/assistant/legacy/deep_research.py`

Parked: nothing offers or calls this. Kept for a later return of the chat's deep research.

## Directory

- [`src/lib/assistant/legacy/`](../legacy.md)

## Imports

- [`src/config.py`](../../../config.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../../foundation/heavy_jobs.py.md)
- [`src/lib/model_access/genai_host.py`](../../model_access/genai_host.py.md)
- [`src/lib/model_access/pi_models.py`](../../model_access/pi_models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TIKTOKEN_CACHE`](#interface-TIKTOKEN_CACHE) | constant | ×0 | ×0 |  | `src/lib/assistant/legacy/deep_research.py:28-30` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/assistant/legacy/deep_research.py:24` |
| [`run_deep_research`](#interface-run_deep_research) | function | ×0 | ×0 | Run GPT-Researcher to completion and return (report, source urls, costs). | `src/lib/assistant/legacy/deep_research.py:35-84` |

<a id="interface-TIKTOKEN_CACHE"></a>

**`TIKTOKEN_CACHE`** · `src/lib/assistant/legacy/deep_research.py:28-30` · constant · ×0 files · ×0 uses

```python
TIKTOKEN_CACHE
```

<a id="interface-log"></a>

**`log`** · `src/lib/assistant/legacy/deep_research.py:24` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-run_deep_research"></a>

**`run_deep_research`** · `src/lib/assistant/legacy/deep_research.py:35-84` · function · ×0 files · ×0 uses

```python
async def run_deep_research(
    query: str,
    *,
    fast_model: str,
    smart_model: str,
    strategic_model: str,
    depth: int,
    breadth: int,
    reasoning_effort: str | None,
    report_type: str,
    fallback_model: str,
) -> tuple[str, list[str], float]
```

Run GPT-Researcher to completion and return (report, source urls, costs).
