# `db/schema/0061_drop_decided_entries.sql`

Schema step that drops the unused table of decisions agents took for the owner, if it holds none.

Consumes:
- The `decided_entries` table of the base schema

Provides:
- A schema without that table where it was empty

Facts:
- A database with recorded decisions keeps the table, so none is lost

## Directory

- [`db/schema/`](../schema.md)
