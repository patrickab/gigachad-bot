---
# Supervisor threads: a coding thread that drives agent-factory tasks. Includes `coding`, adds the factory and
# brainstorm tools served over MCP (serverTools.factory) and hides the user memory tools and prompt extension (only
# coding remembers) and agent-factory's Pi extension (listed by the global place file), so the thread's factory tools
# come only over MCP. The body stays empty. Relative paths resolve against this folder, `~` to home.
name: supervisor
include: coding.role.md
# Runs in the main checkout, not in a workspace.
worktree: false
serverTools:
  factory: [factory, brainstorm]
hide:
  serverTools:
    gigachad: [review_fix_merge, merge_now, hold_merge, resume_merge, request_worktree, memory_tree, memory_read, memory_remember, memory_edit]
  harness:
    pi-bare:
      extensions:
        - ../genai-host/extensions/user-memory.ts
        - ~/.pi/agent/factory/releases/current/src/pi/index.ts
---
