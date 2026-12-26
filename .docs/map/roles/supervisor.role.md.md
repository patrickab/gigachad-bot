# `roles/supervisor.role.md`

Role of threads that drive agent-factory tasks: every thread's setup plus the factory, brainstorm and message tools.
Entry: Role `supervisor`

Consumes:
- The base role `thread`, which it includes
- The factory's tool server has to serve each tool named here: it refuses a grant that names an unknown one

Provides:
- Factory, brainstorm and message tools, served over MCP

Invariants:
- The factory's own Pi extension, which the global place file lists, stays hidden, so the thread gets the factory tools only over MCP
- The body stays empty

Facts:
- Runs in the folder its thread is started in, not in a workspace of its own
- Has neither the user memory nor the review and merge tools: only the coding role adds them

## Directory

- [`roles/`](../roles.md)
