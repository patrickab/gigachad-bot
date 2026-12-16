# `src/lib/web_search.py`

Plan queries and retrieve citation-ready Brave evidence.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/llm_json.py`](llm_json.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`brave_sources`](#interface-brave_sources) | function | ×1 | ×1 | Raises on a misconfigured key or an exhausted quota; the caller renders the message. | `src/lib/web_search.py:134-155` |
| [`evidence_prompt`](#interface-evidence_prompt) | function | ×1 | ×1 |  | `src/lib/web_search.py:97-105` |
| [`plan_query`](#interface-plan_query) | function | ×1 | ×1 | Plan with the caller's fast model, falling back safely when it cannot plan JSON. | `src/lib/web_search.py:120-131` |
| [`source_label`](#interface-source_label) | function | ×1 | ×1 | Return a short unique slug from the hostname, suffixed `-2`, `-3` on collisions within *used*. | `src/lib/web_search.py:54-65` |
| [`BRAVE_CONTEXT_URL`](#interface-BRAVE_CONTEXT_URL) | constant | ×0 | ×0 |  | `src/lib/web_search.py:17` |
| [`QUERY_PLANNER_PROMPT`](#interface-QUERY_PLANNER_PROMPT) | constant | ×0 | ×0 |  | `src/lib/web_search.py:41-51` |
| [`SEARCH_PROFILES`](#interface-SEARCH_PROFILES) | constant | ×0 | ×0 |  | `src/lib/web_search.py:20-39` |
| [`search_plan`](#interface-search_plan) | function | ×0 | ×0 | Pick the query and Brave profile from a planner reply, defaulting to the raw query and `medium`. | `src/lib/web_search.py:108-117` |
| [`sources_from_payload`](#interface-sources_from_payload) | function | ×0 | ×0 | Flatten Brave `grounding` groups into unique-URL sources with snippets joined as content. | `src/lib/web_search.py:68-94` |

<a id="interface-brave_sources"></a>

**`brave_sources`** · `src/lib/web_search.py:134-155` · function · ×1 files · ×1 uses

```python
async def brave_sources(query: str, profile: dict[str, int]) -> list[Source]
```

Raises on a misconfigured key or an exhausted quota; the caller renders the message.

<a id="interface-evidence_prompt"></a>

**`evidence_prompt`** · `src/lib/web_search.py:97-105` · function · ×1 files · ×1 uses

```python
def evidence_prompt(sources: list[Source]) -> str
```

<a id="interface-plan_query"></a>

**`plan_query`** · `src/lib/web_search.py:120-131` · function · ×1 files · ×1 uses

```python
def plan_query(raw_query: str, model: str) -> tuple[str, dict[str, int]]
```

Plan with the caller's fast model, falling back safely when it cannot plan JSON.

<a id="interface-source_label"></a>

**`source_label`** · `src/lib/web_search.py:54-65` · function · ×1 files · ×1 uses

```python
def source_label(url: str, used: set[str]) -> str
```

Return a short unique slug from the hostname, suffixed `-2`, `-3` on collisions within *used*.

<a id="interface-BRAVE_CONTEXT_URL"></a>

**`BRAVE_CONTEXT_URL`** · `src/lib/web_search.py:17` · constant · ×0 files · ×0 uses

```python
BRAVE_CONTEXT_URL
```

<a id="interface-QUERY_PLANNER_PROMPT"></a>

**`QUERY_PLANNER_PROMPT`** · `src/lib/web_search.py:41-51` · constant · ×0 files · ×0 uses

```python
QUERY_PLANNER_PROMPT
```

<a id="interface-SEARCH_PROFILES"></a>

**`SEARCH_PROFILES`** · `src/lib/web_search.py:20-39` · constant · ×0 files · ×0 uses

```python
SEARCH_PROFILES: dict[str, dict[str, int]]
```

<a id="interface-search_plan"></a>

**`search_plan`** · `src/lib/web_search.py:108-117` · function · ×0 files · ×0 uses

```python
def search_plan(raw_query: str, plan: dict[str, Any]) -> tuple[str, dict[str, int]]
```

Pick the query and Brave profile from a planner reply, defaulting to the raw query and `medium`.

<a id="interface-sources_from_payload"></a>

**`sources_from_payload`** · `src/lib/web_search.py:68-94` · function · ×0 files · ×0 uses

```python
def sources_from_payload(payload: dict) -> list[Source]
```

Flatten Brave `grounding` groups into unique-URL sources with snippets joined as content.
