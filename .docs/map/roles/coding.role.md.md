# `roles/coding.role.md`

Base role of agent threads: gigachad's defaults, built-in tools, tool server and repository Pi extensions.

Every other role here includes it. It holds only what is gigachad-specific; the body is empty, so it adds no system prompt of its own. Workbench roles add a per-kind prompt as a contextFiles entry, not as a body.

Consumes:
- harness-bridge's role/place format
- pi-host/extensions/gateway-provider.ts, user-memory.ts, pi-extensions/files.ts (relative to roles/)
- ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts

Provides:
- defaults: harness pi-bare, model anthropic/claude-opus-5-5, thinking medium
- tools read/bash/edit/write; serverTools.gigachad incl. terminal, web, intercom, secrets, browser, memory tools
- harness.pi-bare.extensions and agentDirCopies

Invariants:
- Only coding keeps the memory tools and the user memory extension; including roles hide both
- It sets no `worktree` key: the place setting does not exist in the pinned harness-bridge

Facts:
- roles/workbench-<kind>.role.md include it and add `contextFiles: role:../templates/workbench/<kind>.md`, a static per-role prompt

## Directory

- [`roles/`](../roles.md)
