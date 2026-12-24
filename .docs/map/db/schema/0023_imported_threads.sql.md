# `db/schema/0023_imported_threads.sql`

Records which agent threads were imported from old Pi or OMP session files, and whether they can go on.

Conversations started in a terminal were brought into the app this way; no code adds imports any more. A continuable one is held by the engine; the others are shown read-only from the original file.

Consumes:
- The owner row of 0022_agent_threads.sql
- The original session file at the stored path

Provides:
- The original file of each import, by which thread lists leave the original out beside its import

Invariants:
- One file is imported at most once
- The thread imports library reads the rows and changes only their archived mark

Facts:
- A read-only thread depends on its original file staying in place
- The archived mark counts for read-only threads only; continuable ones are archived in the engine

## Directory

- [`db/schema/`](../schema.md)
