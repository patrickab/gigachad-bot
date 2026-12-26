# `src/lib/assistant/research.py`

Configure and execute GPT-Researcher runs, its chat models served by genai-host's gateway.

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/model_access/pi_models.py`](../model_access/pi_models.py.md)

## Imported by

- [`src/lib/assistant/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run_deep_research`](#interface-run_deep_research) | function | ×1 | ×1 | Run GPT-Researcher to completion and return (report, source urls, costs). | `src/lib/assistant/research.py:31-80` |
| [`TIKTOKEN_CACHE`](#interface-TIKTOKEN_CACHE) | constant | ×0 | ×0 |  | `src/lib/assistant/research.py:24-26` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/assistant/research.py:20` |

<a id="interface-run_deep_research"></a>

**`run_deep_research`** · `src/lib/assistant/research.py:31-80` · function · ×1 files · ×1 uses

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

<a id="interface-TIKTOKEN_CACHE"></a>

**`TIKTOKEN_CACHE`** · `src/lib/assistant/research.py:24-26` · constant · ×0 files · ×0 uses

```python
TIKTOKEN_CACHE
```

<a id="interface-log"></a>

**`log`** · `src/lib/assistant/research.py:20` · constant · ×0 files · ×0 uses

```python
log
```
