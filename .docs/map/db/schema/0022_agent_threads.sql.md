# `db/schema/0022_agent_threads.sql`

Records which user owns each agent thread, which the engine that runs the threads does not know.

The engine has no notion of users, so this table is what keeps one user's agent conversations from another's. Most later thread tables hang off its rows.

Consumes:
- Thread ids given out by the engine

Provides:
- The owner row that per-thread tables reference and are deleted with

Invariants:
- A thread has exactly one owner
- Written only by the thread owners library

Facts:
- The creation time uses the wall clock instead of the transaction's time, so threads registered together still sort newest first

## Directory

- [`db/schema/`](../schema.md)
