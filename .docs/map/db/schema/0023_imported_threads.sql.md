# `db/schema/0023_imported_threads.sql`

Records which agent threads were imported from old Pi or OMP session files, and whether they can go on.

Conversations started in a terminal can be brought into the app. A continuable one is held by the engine; the others are shown read-only from the original file.

Consumes:
- The owner row of 0022_agent_threads.sql
- The original session file at the stored path

Provides:
- The end of the imported history, so the engine's copy of it is not shown twice

Invariants:
- One file is imported at most once
- Written only by the thread imports library

Facts:
- A read-only thread depends on its original file staying in place
- The archived mark counts for read-only threads only; continuable ones are archived in the engine

## Directory

- [`db/schema/`](../schema.md)
