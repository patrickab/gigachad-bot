# `src/lib/assistant/web_search.py`

Retrieve citation-ready web evidence from the Brave LLM-context API for the chat's `web_search` tool…

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/toolcalling.py`](toolcalling.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/lib/assistant/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEARCH_PROFILES`](#interface-SEARCH_PROFILES) | constant | ×1 | ×1 |  | `src/lib/assistant/web_search.py:20-39` |
| [`brave_sources`](#interface-brave_sources) | function | ×1 | ×1 | Raises on an unknown complexity, a misconfigured key or an exhausted quota; the caller renders the message. | `src/lib/assistant/web_search.py:95-119` |
| [`evidence_prompt`](#interface-evidence_prompt) | function | ×1 | ×1 |  | `src/lib/assistant/web_search.py:84-92` |
| [`source_label`](#interface-source_label) | function | ×1 | ×1 | Return a short unique slug from the hostname, suffixed `-2`, `-3` on collisions within *used*. | `src/lib/assistant/web_search.py:41-52` |
| [`BRAVE_CONTEXT_URL`](#interface-BRAVE_CONTEXT_URL) | constant | ×0 | ×0 |  | `src/lib/assistant/web_search.py:17` |
| [`sources_from_payload`](#interface-sources_from_payload) | function | ×0 | ×0 | Flatten Brave `grounding` groups into unique-URL sources with snippets joined as content. | `src/lib/assistant/web_search.py:55-81` |

<a id="interface-SEARCH_PROFILES"></a>

**`SEARCH_PROFILES`** · `src/lib/assistant/web_search.py:20-39` · constant · ×1 files · ×1 uses

```python
SEARCH_PROFILES: dict[str, dict[str, int]]
```

<a id="interface-brave_sources"></a>

**`brave_sources`** · `src/lib/assistant/web_search.py:95-119` · function · ×1 files · ×1 uses

```python
async def brave_sources(query: str, complexity: str) -> list[Source]
```

Raises on an unknown complexity, a misconfigured key or an exhausted quota; the caller renders the message.

<a id="interface-evidence_prompt"></a>

**`evidence_prompt`** · `src/lib/assistant/web_search.py:84-92` · function · ×1 files · ×1 uses

```python
def evidence_prompt(sources: list[Source]) -> str
```

<a id="interface-source_label"></a>

**`source_label`** · `src/lib/assistant/web_search.py:41-52` · function · ×1 files · ×1 uses

```python
def source_label(url: str, used: set[str]) -> str
```

Return a short unique slug from the hostname, suffixed `-2`, `-3` on collisions within *used*.

<a id="interface-BRAVE_CONTEXT_URL"></a>

**`BRAVE_CONTEXT_URL`** · `src/lib/assistant/web_search.py:17` · constant · ×0 files · ×0 uses

```python
BRAVE_CONTEXT_URL
```

<a id="interface-sources_from_payload"></a>

**`sources_from_payload`** · `src/lib/assistant/web_search.py:55-81` · function · ×0 files · ×0 uses

```python
def sources_from_payload(payload: dict) -> list[Source]
```

Flatten Brave `grounding` groups into unique-URL sources with snippets joined as content.
