# `db/schema/0030_imported_threads_synced.sql`

Records how far an imported agent thread has caught up with its original session file.

A terminal session can grow after its import. The mark lets the regular session sweep add only what is new to the engine's copy.

Consumes:
- The table of 0023_imported_threads.sql

Provides:
- The time of the last entry known to be in the engine's copy

Invariants:
- Written only by the thread imports library

Facts:
- An empty mark, on imports made before this step, leads to one full resync
- The mark also advances when a resync is refused because of a conflict, so it does not prove that the content arrived

## Directory

- [`db/schema/`](../schema.md)
