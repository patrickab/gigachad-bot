# `CONTEXT.md`

The project's glossary: what memory, session, chat session and code session mean, and which words to avoid.

Gives people and agents one vocabulary, so names in the interface, code and documents mean the same thing.

Provides:
- The preferred term and the terms to avoid for each concept

Facts:
- A session runs on exactly one engine: a chat session on gigachad's own chat engine with a local model, a code session on a Pi coding agent
- Only the host login has memory; it lives in genai-host's user memory, not in the app's database
- The glossary asks to avoid `thread` for a session, while the database schema and the backend name agent sessions threads

## Directory

- [`.`](../module-map.md)
