# `db/schema/0037_thread_workspace_merge_call_off.sql`

Remembers that a user's message called off a merge and the thread's agent has not been told yet.

The agent was told that the merge starts by itself. Without this mark it would go on believing that after the user stopped it.

Consumes:
- The table of 0032_thread_workspaces.sql

Provides:
- A mark that stays set until a message with the notice reached the agent

Invariants:
- Written only by the thread workspaces library

## Directory

- [`db/schema/`](../schema.md)
