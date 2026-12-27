# `src/lib/assistant/non_user_prompts.py`

System prompts the backend uses itself: study mind maps, Mermaid diagrams and text recognition from images.

The chat's built-in tools use these to get one structured artifact from a model, and the OCR route uses the text recognition one. They are kept apart from the prompts a user picks in the chat, which `PromptStore` serves.

Provides:
- A prompt that answers with one fenced `markmap` block of learning goals for study material
- A prompt that answers with one fenced `mermaid` block for a conversation, without links, HTML or styling directives
- A prompt that transcribes an image literally into Obsidian-flavored Markdown

Invariants:
- Each prompt demands the bare artifact with no prose around it

Facts:
- The text recognition prompt is a normal Python string, so its `\n` sequences reach the model as real line breaks

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imported by

- [`src/backend/routes/ocr.py`](../../backend/routes/ocr.py.md)
- [`src/lib/assistant/chat_skills.py`](chat_skills.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SYS_OCR_TEXT_EXTRACTION`](#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×2 | ×2 |  | `src/lib/assistant/non_user_prompts.py:8-28` |

<a id="interface-SYS_OCR_TEXT_EXTRACTION"></a>

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/assistant/non_user_prompts.py:8-28` · constant · ×2 files · ×2 uses

```python
SYS_OCR_TEXT_EXTRACTION
```
