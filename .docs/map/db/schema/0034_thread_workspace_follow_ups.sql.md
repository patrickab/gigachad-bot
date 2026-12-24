# `db/schema/0034_thread_workspace_follow_ups.sql`

Stores what the backend still has to do by itself after a review or merge of a thread's workspace was asked for.

Review and merge take longer than one request. With the pending step in the database, the backend can carry it on after the user's click or the agent's tool call.

Consumes:
- The table of 0032_thread_workspaces.sql

Provides:
- The pending step, carried on by the workspace follow-ups library

Invariants:
- At most one pending step per workspace, whichever of its threads asked
- Written only by the thread workspaces library, which also defines the record's shape

Facts:
- Empty means nothing is pending

## Directory

- [`db/schema/`](../schema.md)
