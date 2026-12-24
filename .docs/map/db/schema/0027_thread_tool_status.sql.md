# `db/schema/0027_thread_tool_status.sql`

Stores the status lines tool servers show on an agent thread, only the latest text of each.

Consumes:
- Status items the agent host passes on from tool servers
- The owner row of 0022_agent_threads.sql

Provides:
- The current lines of a thread, one per server and key

Invariants:
- A cleared line has no row
- Written only by the thread tool status library

## Directory

- [`db/schema/`](../schema.md)
