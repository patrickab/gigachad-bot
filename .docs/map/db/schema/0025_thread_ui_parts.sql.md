# `db/schema/0025_thread_ui_parts.sql`

Stores output of agent threads that is shown to people beside the conversation, such as long tool output.

Keeping it apart from the conversation lets the interface show the full output without filling the model's context.

Consumes:
- The interface-only parts sent by the agent host, and those the backend makes itself: `!` commands, widget errors, workspace notices
- The owner row of 0022_agent_threads.sql

Provides:
- A thread's parts in time order

Invariants:
- Not given to a model, except a part marked as pending context (the output of a `!` command, a widget's script error), which goes along with the thread's next message
- Nothing here masks secrets: the agent host's tools do it before they send a part, the output of a `!` command is stored as it came
- Written only by the thread UI parts library

Facts:
- The running number keeps parts of the same instant in order

## Directory

- [`db/schema/`](../schema.md)
