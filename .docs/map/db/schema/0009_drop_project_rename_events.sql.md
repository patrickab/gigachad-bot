# `db/schema/0009_drop_project_rename_events.sql`

Removes project renames from the change log again and restores its three allowed resource kinds.

Consumes:
- The constraint and rows of 0008_project_rename_events.sql

Provides:
- A change log that holds only document, asset and vault folder changes

Facts:
- The rows are deleted before the constraint is set: the other order fails on a database that holds such rows

## Directory

- [`db/schema/`](../schema.md)
