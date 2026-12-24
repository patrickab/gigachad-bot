# `db/schema/0037_thread_workspace_merge_call_off.sql`

Unused column for a merge the user called off before the thread's agent was told of it.

No code reads or sets the mark: when the user objects to a merge, the agent holds it with a tool of its own, which drops the pending step of 0034_thread_workspace_follow_ups.sql or marks the hold in it.

Consumes:
- The table of 0032_thread_workspaces.sql

## Directory

- [`db/schema/`](../schema.md)
