# `roles/supervisor.role.md`

Role of threads that drive agent-factory tasks: a coding thread with the factory and brainstorm tools.
Entry: Role `supervisor`

Consumes:
- The `coding` role, which it includes

Provides:
- Factory and brainstorm tools, served over MCP

Invariants:
- The factory's own Pi extension stays hidden, so the thread gets the factory tools only over MCP
- The body stays empty

Facts:
- Runs in the folder its thread is started in, not in a workspace of its own
- Hides the user memory and the review and merge tools of the coding role

## Directory

- [`roles/`](../roles.md)
