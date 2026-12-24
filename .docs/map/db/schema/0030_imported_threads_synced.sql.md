# `db/schema/0030_imported_threads_synced.sql`

Records how far an imported agent thread has caught up with its original session file.

A terminal session can grow after its import. The mark tells whether the original got entries the engine's copy lacks, in which case thread lists show the original beside its import.

Consumes:
- The table of 0023_imported_threads.sql

Provides:
- The time of the last entry known to be in the engine's copy, read by the thread imports library

Invariants:
- An empty mark means unknown, and the import then counts as synced

Facts:
- No code writes the column: the resync its comment describes does not run, so marks stay as they are
- Comparing a mark needs the last entry time of the original file, which is read from disk

## Directory

- [`db/schema/`](../schema.md)
