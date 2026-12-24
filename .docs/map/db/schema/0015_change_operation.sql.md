# `db/schema/0015_change_operation.sql`

Adds the kind of operation to change notifications, so devices can tell a deletion from an edit.

Consumes:
- The operation column the change log has had from the start

Provides:
- The notification message in force: sequence, user, resource, version, operation, device and new key

Facts:
- A further field needs a new step that restates the whole function

## Directory

- [`db/schema/`](../schema.md)
