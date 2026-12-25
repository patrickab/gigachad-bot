# `src/lib/web_search.py`

Web search for chats: fetches citable evidence for a query from the Brave search API.

The chat model writes the query and rates how much research it needs, which sets how many pages and tokens are fetched; no model is called here. The results become labelled sources and an instruction that makes the answering model cite them.

Consumes:
- Brave's LLM-context endpoint, authenticated with `BRAVE_API_KEY` from the backend's environment

Provides:
- The result budgets per complexity (easy, medium, complex), whose names are the `web_search` tool's accepted values
- Sources with unique URLs and unique short labels, which the answer cites in square brackets
- An instruction that limits the answer to the evidence and marks web content as untrusted

Invariants:
- Labels are unique within one result set, since the answer's citations refer to sources by label only

Facts:
- An unknown complexity raises `ValueError` before any request
- A missing or rejected key and an exhausted quota raise `RuntimeError` with a text meant for the user; the caller renders it
- A label comes from the first host name part that is not `www` or a common ending, so `en.wikipedia.org` is labelled `en`

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/toolcalling.py`](toolcalling.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SEARCH_PROFILES`](#interface-SEARCH_PROFILES) | constant | ×1 | ×1 |  | `src/lib/web_search.py:20-39` |
| [`brave_sources`](#interface-brave_sources) | function | ×1 | ×1 | Raises on an unknown complexity, a misconfigured key or an exhausted quota; the caller renders the message. | `src/lib/web_search.py:95-119` |
| [`evidence_prompt`](#interface-evidence_prompt) | function | ×1 | ×1 |  | `src/lib/web_search.py:84-92` |
| [`source_label`](#interface-source_label) | function | ×1 | ×1 | Return a short unique slug from the hostname, suffixed `-2`, `-3` on collisions within *used*. | `src/lib/web_search.py:41-52` |
| [`BRAVE_CONTEXT_URL`](#interface-BRAVE_CONTEXT_URL) | constant | ×0 | ×0 |  | `src/lib/web_search.py:17` |
| [`sources_from_payload`](#interface-sources_from_payload) | function | ×0 | ×0 | Flatten Brave `grounding` groups into unique-URL sources with snippets joined as content. | `src/lib/web_search.py:55-81` |

<a id="interface-SEARCH_PROFILES"></a>

**`SEARCH_PROFILES`** · `src/lib/web_search.py:20-39` · constant · ×1 files · ×1 uses

```python
SEARCH_PROFILES: dict[str, dict[str, int]]
```

<a id="interface-brave_sources"></a>

**`brave_sources`** · `src/lib/web_search.py:95-119` · function · ×1 files · ×1 uses

```python
async def brave_sources(query: str, complexity: str) -> list[Source]
```

Raises on an unknown complexity, a misconfigured key or an exhausted quota; the caller renders the message.

<a id="interface-evidence_prompt"></a>

**`evidence_prompt`** · `src/lib/web_search.py:84-92` · function · ×1 files · ×1 uses

```python
def evidence_prompt(sources: list[Source]) -> str
```

<a id="interface-source_label"></a>

**`source_label`** · `src/lib/web_search.py:41-52` · function · ×1 files · ×1 uses

```python
def source_label(url: str, used: set[str]) -> str
```

Return a short unique slug from the hostname, suffixed `-2`, `-3` on collisions within *used*.

<a id="interface-BRAVE_CONTEXT_URL"></a>

**`BRAVE_CONTEXT_URL`** · `src/lib/web_search.py:17` · constant · ×0 files · ×0 uses

```python
BRAVE_CONTEXT_URL
```

<a id="interface-sources_from_payload"></a>

**`sources_from_payload`** · `src/lib/web_search.py:55-81` · function · ×0 files · ×0 uses

```python
def sources_from_payload(payload: dict) -> list[Source]
```

Flatten Brave `grounding` groups into unique-URL sources with snippets joined as content.
