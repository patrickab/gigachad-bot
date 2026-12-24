# `db/schema/0014_change_moved_to.sql`

Records where a renamed resource went, so devices that show the old name follow it.

Consumes:
- The change log and its notification function

Provides:
- The new key in the old key's change row and in the notification

Facts:
- It replaces the whole notification function; 0015_change_operation.sql replaces it again

## Directory

- [`db/schema/`](../schema.md)
