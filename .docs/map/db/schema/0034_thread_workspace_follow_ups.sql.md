# `db/schema/0034_thread_workspace_follow_ups.sql`

Stores what the backend still has to do by itself after a user clicked Review on a thread's workspace.

Review and merge take longer than one request. With the pending step in the database, the backend can carry it on after the click.

Consumes:
- The table of 0032_thread_workspaces.sql

Provides:
- The pending step, carried on by the workspace follow-ups library

Invariants:
- At most one pending step per workspace, whichever of its threads was clicked
- Written only by the thread workspaces library, which also defines the record's shape

Facts:
- Empty means nothing is pending

## Directory

- [`db/schema/`](../schema.md)
