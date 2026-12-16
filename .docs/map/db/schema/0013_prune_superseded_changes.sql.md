# `db/schema/0013_prune_superseded_changes.sql`

Sync replay sends only the latest change per resource, so every older row of the same (user, kind, key) is redundant.…

## Directory

- [`db/schema/`](../schema.md)
