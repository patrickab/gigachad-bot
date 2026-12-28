# `src/lib/assistant/chat_skills.py`

Defines the `$name` skills of the plain chat and recognises a message that calls one.

Consumes:
- The layout of the attached-files block the frontend puts ahead of the typed text
- The OCR system prompt

Provides:
- The called skill and its request, attached files included
- The split of a message into its attached-files block and the typed text

Invariants:
- The pattern for the attached-files block must match what `features/chat/attachments.ts` writes; `tests/test_chat_tools.py` checks the split against cases in a JSON file the frontend's tests read too

Facts:
- The attached-files block reaches to the last end mark, so the text of an attached file never calls a skill

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/non_user_prompts.py`](non_user_prompts.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHAT_SKILLS`](#interface-CHAT_SKILLS) | constant | ×1 | ×1 |  | `src/lib/assistant/chat_skills.py:24-32` |
| [`called_skill`](#interface-called_skill) | function | ×1 | ×1 | The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls… | `src/lib/assistant/chat_skills.py:44-53` |
| [`ChatSkill`](#interface-ChatSkill) | class | ×0 | ×0 |  | `src/lib/assistant/chat_skills.py:15-21` |
| [`split_attached_files`](#interface-split_attached_files) | function | ×0 | ×0 | The block of attached files the browser puts ahead of a message, empty for none, and the text the user typed. | `src/lib/assistant/chat_skills.py:38-41` |

<a id="interface-CHAT_SKILLS"></a>

**`CHAT_SKILLS`** · `src/lib/assistant/chat_skills.py:24-32` · constant · ×1 files · ×1 uses

```python
CHAT_SKILLS
```

<a id="interface-called_skill"></a>

**`called_skill`** · `src/lib/assistant/chat_skills.py:44-53` · function · ×1 files · ×1 uses

```python
def called_skill(message: str) -> tuple[ChatSkill, str] | None
```

The skill the typed text of *message* opens with and what it asks of it, attached files included. None when it calls none.

<a id="interface-ChatSkill"></a>

**`ChatSkill`** · `src/lib/assistant/chat_skills.py:15-21` · class · ×0 files · ×0 uses

```python
class ChatSkill
```

<a id="interface-split_attached_files"></a>

**`split_attached_files`** · `src/lib/assistant/chat_skills.py:38-41` · function · ×0 files · ×0 uses

```python
def split_attached_files(message: str) -> tuple[str, str]
```

The block of attached files the browser puts ahead of a message, empty for none, and the text the user typed.
