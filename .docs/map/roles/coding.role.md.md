# `roles/coding.role.md`

Base role of agent threads: gigachad's defaults, built-in tools, tool server and repository Pi extensions.

Every other role here includes it. It holds only what is gigachad-specific; the owner's home instruction files, skills, user Pi extensions, agent-dir items, settings keys and the workspace's AGENTS.md come from the global place file, the repository's AGENTS.md from .agents/place.md. The body is empty, so it adds no system prompt.

Consumes:
- harness-bridge's role/place format (loadRole, resolvePlace)
- pi-host/extensions/gateway-provider.ts, pi-host/extensions/user-memory.ts, pi-extensions/files.ts (relative to roles/)

Provides:
- defaults: harness pi-bare, model anthropic/claude-opus-5-5, thinking medium
- tools read/bash/edit/write
- serverTools.gigachad including the four user memory tools
- harness.pi-bare.extensions: gateway provider, user memory prompt, files

Invariants:
- Only coding keeps the memory tools and the user memory extension; including roles hide both
- No harness-neutral or owner-home items here: they belong to the global place file
- Its Pi extensions load after the global file's user extensions (lower places merge first)

Facts:
- Extension entries stay relative in the resolved extras; the consumer resolves them against roles/

## Directory

- [`roles/`](../roles.md)
