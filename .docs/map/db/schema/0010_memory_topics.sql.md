# `db/schema/0010_memory_topics.sql`

Rewrites stored memory files from `category` to `topic`: file names and JSON fields.

Memory (facts about the user or a project) was stored as JSON documents when this step was written. It converts the content in place. No code reads these documents any more: memory lives in genai-host's user memory.

Consumes:
- The global and per-project memory documents, as UTF-8 JSON arrays

Provides:
- Topic files named topics.json with a `summary` field, and memory lists with a `topic` field

Facts:
- A document that cannot be converted is skipped with a warning and stays in the old form, so one broken file never stops the schema update
- It raises each document's version but writes no change-log row, so other devices are not told

## Directory

- [`db/schema/`](../schema.md)
