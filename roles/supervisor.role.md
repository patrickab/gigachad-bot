---
# Supervisor threads: they drive agent-factory tasks. Includes `thread`, adds the factory, brainstorm and message tools served
# over MCP (serverTools.factory) and hides agent-factory's Pi extension (listed by the global place file), so the
# thread's factory tools come only over MCP. The body stays empty. Relative paths resolve against this folder, `~` to home.
name: supervisor
include: thread.role.md
serverTools:
  factory: [factory, brainstorm, factory_message]
hide:
  harness:
    pi-bare:
      extensions:
        - ~/.pi/agent/factory/releases/current/src/pi/index.ts
---
