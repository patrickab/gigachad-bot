# `db/schema/0031_thread_configs.sql`

Stores each agent thread's role and the settings in which it deviates from the defaults.

The agent host works out a thread's model, tools and prompts before each turn from its role and its folder. Storing only the deviations lets a changed default reach existing threads.

Consumes:
- The owner row of 0022_agent_threads.sql

Provides:
- The role and deviations the agent host resolves before it starts a turn; when that fails, the turn runs on the thread's previous setup

Invariants:
- An empty record follows the defaults in everything
- Written only by the thread configs library

Facts:
- The deviations are stored word for word and not checked by the database; the library accepts harness, model, thinking, hidden tools and context files, more than the comment here names

## Directory

- [`db/schema/`](../schema.md)
