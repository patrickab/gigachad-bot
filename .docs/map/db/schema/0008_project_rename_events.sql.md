# `db/schema/0008_project_rename_events.sql`

Superseded step that let project renames be written to the change log; the next step takes it back.

Consumes:
- The resource kind constraint of the change log

Facts:
- The kind `project_rename` is not allowed in a current database: 0009_drop_project_rename_events.sql deletes such rows and restores the constraint

## Directory

- [`db/schema/`](../schema.md)
