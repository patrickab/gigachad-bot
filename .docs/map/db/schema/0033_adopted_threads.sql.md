# `db/schema/0033_adopted_threads.sql`

Marks agent threads that had no owner in the engine and were given to the host's owner login.

Sessions started in a terminal are known to the engine but to no user. Adopting one makes it a thread in the app without copying anything.

Consumes:
- The owner row of 0022_agent_threads.sql

Provides:
- Which threads were adopted rather than created in the app

Invariants:
- Written only by the thread owners library

## Directory

- [`db/schema/`](../schema.md)
