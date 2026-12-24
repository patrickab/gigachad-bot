# `src/lib/prompts`

System prompts the backend uses itself: study mind maps, Mermaid diagrams and text recognition from images.

The backend sends these when it needs one structured result from a model, such as a diagram of a conversation, so each prompt demands the bare result with no prose around it. They are kept apart from the prompts a user picks in the chat, which a separate prompt store serves.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`__init__.py`](prompts/__init__.py.md)                 | Empty package marker for the backend's internal prompts. |
| [`non_user_prompts.py`](prompts/non_user_prompts.py.md) | System prompts the backend uses itself: study mind maps, Mermaid diagrams and text recognition from images. |

## Imported by

- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/`](../lib.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SYS_OCR_TEXT_EXTRACTION`](prompts/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×2 | ×2 |  | `src/lib/prompts/non_user_prompts.py:57-77` |
| [`SYS_DIAGRAM_MERMAID`](prompts/non_user_prompts.py.md#interface-SYS_DIAGRAM_MERMAID) | constant | ×1 | ×1 |  | `src/lib/prompts/non_user_prompts.py:40-55` |
| [`SYS_STUDY_MINDMAP`](prompts/non_user_prompts.py.md#interface-SYS_STUDY_MINDMAP) | constant | ×1 | ×1 |  | `src/lib/prompts/non_user_prompts.py:8-38` |

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/prompts/non_user_prompts.py:57-77` · constant · ×2 files · ×2 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`SYS_DIAGRAM_MERMAID`** · `src/lib/prompts/non_user_prompts.py:40-55` · constant · ×1 files · ×1 uses

```python
SYS_DIAGRAM_MERMAID
```

**`SYS_STUDY_MINDMAP`** · `src/lib/prompts/non_user_prompts.py:8-38` · constant · ×1 files · ×1 uses

```python
SYS_STUDY_MINDMAP
```
