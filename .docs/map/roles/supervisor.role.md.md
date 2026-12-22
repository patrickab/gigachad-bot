# `roles/supervisor.role.md`

Role of supervisor threads: includes coding, adds agent-factory's MCP tools, hides memory and the factory Pi extension.

serverTools.factory makes the consumer issue a factory grant; hiding agent-factory's Pi extension (listed by the global place file) keeps the factory tools MCP-only. Also the role the tool server's fixed terminal-Pi token claims.

Consumes:
- roles/coding.role.md through include
- the global place file's pi-bare extension ~/.pi/agent/factory/releases/current/src/pi/index.ts (hidden)

Provides:
- serverTools.factory [factory, brainstorm]
- hide of the four memory tools, the user memory extension and agent-factory's Pi extension

Invariants:
- Differs from coding only by these items (pi-host/test/roles.test.ts)

## Directory

- [`roles/`](../roles.md)
