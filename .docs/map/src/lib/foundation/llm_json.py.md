# `src/lib/foundation/llm_json.py`

Pulls the JSON object out of a model's answer that wraps it in code fences or prose.

Consumes:
- The raw text of a model answer

Provides:
- The first JSON object as a dictionary, or a ValueError when none parses

Facts:
- Parsing starts at the first `{`, so prose with a brace before the object makes it fail
- Only objects are found; for an array of objects the first element is returned

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/lib/assistant/toolcalling.py`](../assistant/toolcalling.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`extract_json_from_llm`](#interface-extract_json_from_llm) | function | ×1 | ×1 | The first JSON object in *text*, without the prose or code fence around it. ValueError when none parses. | `src/lib/foundation/llm_json.py:7-13` |

<a id="interface-extract_json_from_llm"></a>

**`extract_json_from_llm`** · `src/lib/foundation/llm_json.py:7-13` · function · ×1 files · ×1 uses

```python
def extract_json_from_llm(text: str) -> dict[str, Any]
```

The first JSON object in *text*, without the prose or code fence around it. ValueError when none parses.
