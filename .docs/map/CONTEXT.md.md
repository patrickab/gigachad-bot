# `CONTEXT.md`

The project's glossary: what memory, sessions, branches and worktrees mean, and which words to avoid.

Gives people and agents one vocabulary, so names in the interface, code and documents mean the same thing.

Provides:
- The preferred term and the terms to avoid for each concept

Facts:
- A session runs on exactly one engine: a chat session on gigachad's own chat engine, a code session on a Pi coding agent; the glossary ties chats to a local model, though their model picker also offers the hosted models of the gateway
- Only the host login has memory; it lives in genai-host's user memory, not in the app's database
- The glossary asks to avoid `thread` for a session, while the database schema and the backend name agent sessions threads
- A central worktree is shared by a code session, its forks and side questions, and is never merged or deleted while an agent works in it; a task worktree belongs to one coder and merges into the central branch
- A code session that is reading runs read-only in the main checkout instead of its central worktree, so it holds up no merge; a worktree request takes it back to a worktree

## Directory

- [`.`](../module-map.md)
