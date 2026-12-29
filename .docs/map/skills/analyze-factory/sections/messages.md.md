# `skills/analyze-factory/sections/messages.md`

Part of the factory analysis skill on whether messages between agents arrive and get answers.

Consumes:
- The `messages`, `tasks` and `reviews` frames of `frames.py`

Provides:
- Queries for stuck, dropped and returned messages, answer times, and tasks with direct messages against the rest

Facts:
- Messages between chats (gigachad's intercom) are not in these records
- A null outcome means not received when last exported
- Only some recipients may rightly let a message wait, so settle time is judged per role

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
