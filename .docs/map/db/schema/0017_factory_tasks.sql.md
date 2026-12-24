# `db/schema/0017_factory_tasks.sql`

Creates the first tables for the agent factory's repositories and tasks, which no code reads any more.

The factory runs coding agents on a repository. Its records later moved from the database into the factory's own store, and 0020_factory_rows_migrated.sql marks which rows have gone.

Provides:
- The tables 0020_factory_rows_migrated.sql adds its marks to

Facts:
- A repository is identified by the absolute path of its main checkout
- A task's state is not in the row: it lives in the task's Pi session file
- A task without worktree and branch worked in the checkout itself

## Directory

- [`db/schema/`](../schema.md)
