# `db/schema/0035_thread_workspace_continuation.sql`

Remembers that a thread moved to a fresh workspace and its agent has not been told yet.

After a thread's workspace landed or was released, the thread can continue in a new one. Its history still names the old worktree, which another session can hold by then, so the agent has to hear of the move.

Consumes:
- The table of 0032_thread_workspaces.sql

Provides:
- A mark that stays set until a message with the notice reached the agent

Invariants:
- Written only by the thread workspaces library

## Directory

- [`db/schema/`](../schema.md)
