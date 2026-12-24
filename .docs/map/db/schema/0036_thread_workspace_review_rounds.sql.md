# `db/schema/0036_thread_workspace_review_rounds.sql`

Counts the reviews an agent started on its own, so a review and fix loop always returns to the user.

Consumes:
- The table of 0032_thread_workspaces.sql, with the pending step of 0034_thread_workspace_follow_ups.sql

Provides:
- The number of reviews since the user last had a say; the backend refuses more than its limit

Facts:
- The limit itself is in the thread workspaces library, not in the database
- It also clears pending steps of the kind `brief`: the agent hands its brief over with the review, so the backend never waits for one

## Directory

- [`db/schema/`](../schema.md)
