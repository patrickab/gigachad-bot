# `db/schema/0015_change_operation.sql`

Adds the kind of operation to change notifications, so devices can tell a deletion from an edit.

Consumes:
- The operation column the change log has had from the start

Provides:
- The fields of the notification message that later steps keep

Facts:
- Its function and trigger are replaced by 0039_change_commit_order.sql, which holds the message in force

## Directory

- [`db/schema/`](../schema.md)
