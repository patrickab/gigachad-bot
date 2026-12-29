# `db/schema/0062_drop_unused_factory_parts.sql`

Schema step that removes unused factory tables, if empty, and database columns nothing reads or writes.

Consumes:
- Tables of the base schema

Provides:
- `factory_tasks` dropped when empty, and then `factory_repo_settings` when also empty
- Dropped columns of `thread_factory_sessions`, `thread_workspaces`, `thread_ui_parts` and `devices`

Invariants:
- `thread_factory_sessions` keeps `thread_id`, which hides imported factory sessions

Facts:
- The columns are dropped with their data, unlike the tables, which stay when they hold rows

## Directory

- [`db/schema/`](../schema.md)
