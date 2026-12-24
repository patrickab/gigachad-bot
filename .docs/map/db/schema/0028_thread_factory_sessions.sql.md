# `db/schema/0028_thread_factory_sessions.sql`

Marks threads imported from the factory's own agents, kept for later analysis and hidden from the lists.

Consumes:
- The factory's session files
- The owner row of 0022_agent_threads.sql

Provides:
- The role of each such session and the task or other caller it worked for

Invariants:
- One session file is imported at most once: its path is unique in the table
- No code adds rows any more; the thread owners library reads the table to hide these threads

Facts:
- Hidden threads stay readable by their id

## Directory

- [`db/schema/`](../schema.md)
