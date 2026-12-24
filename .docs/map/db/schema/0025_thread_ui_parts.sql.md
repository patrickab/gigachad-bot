# `db/schema/0025_thread_ui_parts.sql`

Stores long tool output of agent threads that people see but the model never does.

Keeping it apart from the conversation lets the interface show the full output without filling the model's context.

Consumes:
- The interface-only parts sent by the agent host
- The owner row of 0022_agent_threads.sql

Provides:
- A thread's parts in time order

Invariants:
- Never fed back to a model
- Tools mask secrets before a part arrives: nothing here does it
- Written only by the thread UI parts library

Facts:
- The running number keeps parts of the same instant in order

## Directory

- [`db/schema/`](../schema.md)
