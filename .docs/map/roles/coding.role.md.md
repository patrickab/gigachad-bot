# `roles/coding.role.md`

Base role of agent threads: gigachad's defaults, built-in tools, tool server and repository Pi extensions.

Every other role here includes it. It holds only what is gigachad-specific; the body is empty, so it adds no system prompt of its own. Workbench roles add a per-kind prompt as a contextFiles entry, not as a body.

Consumes:
- harness-bridge's role/place format
- pi-host/extensions/gateway-provider.ts, user-memory.ts, pi-extensions/files.ts (relative to roles/)
- ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts

Provides:
- defaults: harness pi-bare, model anthropic/claude-opus-5-5, thinking medium
- worktree: true, so each coding thread in a factory-registered repository gets its own factory workspace
- tools read/bash/edit/write; serverTools.gigachad incl. terminal, web, intercom, secrets, browser, memory tools
- harness.pi-bare.codemode: true, Pi's codemode tool; honoured only by the Pi engine, ignored on t3
- harness.pi-bare.extensions and agentDirCopies

Invariants:
- Only coding keeps the memory tools and the user memory extension; including roles hide both
- Including roles inherit codemode (nearest-wins merge along the include chain) unless their own file sets it
- Codemode is switched here only; no gigachad code turns it on or off (contract codemode-calls)

Facts:
- roles/workbench-<kind>.role.md include it and add `contextFiles: role:../templates/workbench/<kind>.md`, a static per-role prompt
- pi-host/test/roles.test.ts asserts the resolved definition carries extras.codemode true for coding and supervisor

## Directory

- [`roles/`](../roles.md)
