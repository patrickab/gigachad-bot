# `src/lib/llm_json.py`

Extract JSON from chatty LLM responses.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/toolcalling.py`](toolcalling.py.md)
- [`src/lib/web_search.py`](web_search.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`extract_json_from_llm`](#interface-extract_json_from_llm) | function | ×2 | ×2 | Strip fences, then parse the first JSON object, ignoring any prose around it. | `src/lib/llm_json.py:7-25` |

<a id="interface-extract_json_from_llm"></a>

**`extract_json_from_llm`** · `src/lib/llm_json.py:7-25` · function · ×2 files · ×2 uses

```python
def extract_json_from_llm(text: str) -> dict[str, Any]
```

Strip fences, then parse the first JSON object, ignoring any prose around it.

Raises ValueError (or its subclass `json.JSONDecodeError`) when no object parses.
