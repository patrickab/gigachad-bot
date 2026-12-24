# `src/lib/research.py`

Runs a deep web research job with GPT-Researcher and returns its report, sources and cost.

Consumes:
- genai-host's gateway for the chat models, with its gateway-only token
- Ollama for embeddings, which the gateway does not serve
- DuckDuckGo as the search engine

Provides:
- A finished report with its distinct source URLs and cost
- Fallback to a given model for each unset research role

Invariants:
- Runs must not overlap: GPT-Researcher reads its settings from process-wide environment variables

State:
- A process-wide lock and, during a run, changed environment variables that are restored afterwards
- A token encoding cache in the user's cache folder, or in TIKTOKEN_CACHE_DIR when that is set

Facts:
- A failed download of the token encodings makes the report empty without an error, so their cache is kept outside /tmp
- Processes started during a run inherit the changed environment, hence the restricted token and a provider that leaves OPENAI_API_KEY alone
- The reasoning effort does not reach deep research's planning and learnings calls
- Source URLs come from two lists, because search hits used as they came are missing from the scraped ones
- The research library is imported only when a run starts because it is heavy

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)

## Imported by

- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`run_deep_research`](#interface-run_deep_research) | function | ×1 | ×1 | Run GPT-Researcher to completion and return (report, source urls, costs). | `src/lib/research.py:43-99` |
| [`RESEARCH_ENV_LOCK`](#interface-RESEARCH_ENV_LOCK) | constant | ×0 | ×0 |  | `src/lib/research.py:20` |
| [`TIKTOKEN_CACHE`](#interface-TIKTOKEN_CACHE) | constant | ×0 | ×0 |  | `src/lib/research.py:23-25` |
| [`temp_environ`](#interface-temp_environ) | function | ×0 | ×0 | Set env vars for the block, restore originals on exit. | `src/lib/research.py:29-40` |

<a id="interface-run_deep_research"></a>

**`run_deep_research`** · `src/lib/research.py:43-99` · function · ×1 files · ×1 uses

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

<a id="interface-RESEARCH_ENV_LOCK"></a>

**`RESEARCH_ENV_LOCK`** · `src/lib/research.py:20` · constant · ×0 files · ×0 uses

```python
RESEARCH_ENV_LOCK
```

<a id="interface-TIKTOKEN_CACHE"></a>

**`TIKTOKEN_CACHE`** · `src/lib/research.py:23-25` · constant · ×0 files · ×0 uses

```python
TIKTOKEN_CACHE
```

<a id="interface-temp_environ"></a>

**`temp_environ`** · `src/lib/research.py:29-40` · function · ×0 files · ×0 uses

```python
def temp_environ(**vals: str) -> Iterator[None]
```

Set env vars for the block, restore originals on exit.
