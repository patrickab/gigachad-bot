# `db/schema/0060_drop_decision_asks.sql`

Schema step that drops the unused table of agents' questions to the owner, if it holds none.

Consumes:
- The `decision_asks` table of the base schema

Provides:
- A schema without that table where it was empty

Facts:
- A database with stored questions keeps the table, so none is lost

## Directory

- [`db/schema/`](../schema.md)
