# `src/lib/assistant/chat_skills.py`

Defines the `$name` skills of the plain chat and recognises a message that calls one.

Consumes:
- The layout of the attached-files block the frontend puts ahead of the typed text
- The OCR system prompt

Provides:
- The called skill and its request, attached files included

Invariants:
- The pattern for the attached-files block must match what `features/chat/attachments.ts` writes

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/non_user_prompts.py`](non_user_prompts.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHAT_SKILLS`](#interface-CHAT_SKILLS) | constant | ×1 | ×1 |  | `src/lib/assistant/chat_skills.py:25-33` |
| [`called_skill`](#interface-called_skill) | function | ×1 | ×1 | The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls… | `src/lib/assistant/chat_skills.py:40-46` |
| [`ChatSkill`](#interface-ChatSkill) | class | ×0 | ×0 |  | `src/lib/assistant/chat_skills.py:15-22` |

<a id="interface-CHAT_SKILLS"></a>

**`CHAT_SKILLS`** · `src/lib/assistant/chat_skills.py:25-33` · constant · ×1 files · ×1 uses

```python
CHAT_SKILLS
```

<a id="interface-called_skill"></a>

**`called_skill`** · `src/lib/assistant/chat_skills.py:40-46` · function · ×1 files · ×1 uses

```python
def called_skill(message: str) -> tuple[ChatSkill, str] | None
```

The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none.

<a id="interface-ChatSkill"></a>

**`ChatSkill`** · `src/lib/assistant/chat_skills.py:15-22` · class · ×0 files · ×0 uses

```python
class ChatSkill
```
