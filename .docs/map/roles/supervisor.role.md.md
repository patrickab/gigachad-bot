# `roles/supervisor.role.md`

Role of threads that drive agent-factory tasks: the base setup plus the factory, brainstorm and message tools.
Entry: Role `supervisor`, for threads that drive factory tasks

Consumes:
- The base role `thread`, which it includes
- The factory's tool server, for the tools `factory`, `brainstorm` and `intercom`
- The installed factory release under the user's Pi folder, whose Pi extension it hides

Provides:
- Threads with the factory, brainstorm and message tools served over MCP

Invariants:
- The factory's Pi extension, which the global place file lists, stays hidden, so the thread gets the factory tools only over MCP
- The body stays empty

Facts:
- The hidden extension is matched by its path under `releases/current/`
- Includes `thread`, not `coding`: no workspace of its own, and none of the coding role's review, merge or memory tools

## Directory

- [`roles/`](../roles.md)
