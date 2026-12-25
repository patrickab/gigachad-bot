# `roles/supervisor.role.md`

Role of threads that drive agent-factory tasks: the setup every thread gets, with the factory and brainstorm tools.
Entry: Role `supervisor`

Consumes:
- The base role `thread`, which it includes

Provides:
- Factory and brainstorm tools, served over MCP

Invariants:
- The factory's own Pi extension, which the global place file lists, stays hidden, so the thread gets the factory tools only over MCP
- The body stays empty

Facts:
- Runs in the folder its thread is started in, not in a workspace of its own
- Has neither the user memory nor the review and merge tools: only the coding role adds them

## Directory

- [`roles/`](../roles.md)
