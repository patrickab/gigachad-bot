# `src/lib/assistant/non_user_prompts.py`

Holds the system prompt that makes a model transcribe an image into Markdown.

It is kept apart from the prompts a user picks in a chat.

Provides:
- The OCR prompt, used by the OCR route and the chat's `latex-ocr` skill

Facts:
- The file switches off ruff's line-length check (`E501`)

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imported by

- [`src/backend/routes/ocr.py`](../../backend/routes/ocr.py.md)
- [`src/lib/assistant/chat_skills.py`](chat_skills.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SYS_OCR_TEXT_EXTRACTION`](#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×2 | ×2 |  | `src/lib/assistant/non_user_prompts.py:4-24` |

<a id="interface-SYS_OCR_TEXT_EXTRACTION"></a>

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/assistant/non_user_prompts.py:4-24` · constant · ×2 files · ×2 uses

```python
SYS_OCR_TEXT_EXTRACTION
```
