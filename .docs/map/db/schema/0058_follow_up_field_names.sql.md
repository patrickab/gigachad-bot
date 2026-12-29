# `db/schema/0058_follow_up_field_names.sql`

Schema step that renames the fields of threads' stored pending follow-ups and worktree requests.

A follow-up is what the backend still does by itself after a review or merge was asked for. The stored data gets the field names of its models, so that one pending during a deploy continues.

Consumes:
- The field names of the models in lib/threads/workspace_follow_up_store.py

Provides:
- `attempt` becomes `review_number`, `fix_attempt` or `used_tries` by the follow-up's kind, `after_merge` and `new_worktree` become `wake_notes` and `wakes_in_new_worktree`

Facts:
- A key without a value is left out and read as the model's default
- One unread pending follow-up would stop the follow-ups of every thread

## Directory

- [`db/schema/`](../schema.md)
