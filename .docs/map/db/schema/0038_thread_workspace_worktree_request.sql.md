# `db/schema/0038_thread_workspace_worktree_request.sql`

Database step that stores a read-only agent's pending request for a worktree of its own to make changes in.

An agent thread that only reads the main checkout can ask for a worktree, a separate working copy, once it has to change something. The request is kept with the thread's workspace record until the thread is idle, when the backend's follow-up job carries it out, or until a message of the user takes it along first.

Consumes:
- The `thread_workspaces` table of an earlier schema step

Provides:
- A nullable JSON column for the pending request, and an index over the threads that have one

Invariants:
- NULL means no request is pending
- The JSON follows the `WorktreeRequest` shape of `src/lib/thread_workspaces.py`, which the header names as the only writer; the database does not check it

Facts:
- The request has a column of its own because `follow_up` can still be occupied by a merge under way
- The index covers only rows with a request, so a query has to filter on `worktree_request IS NOT NULL` to use it

## Directory

- [`db/schema/`](../schema.md)
