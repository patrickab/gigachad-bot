# `src/frontend/AGENTS.md`

Tells coding agents to read the installed Next.js version's own docs before writing frontend code.

Consumes:
- The guides shipped inside the installed `next` package

Provides:
- The Next.js rule for agents working in the frontend

Facts:
- `next dev` writes this block and adds it again when it is removed, so it stays committed

## Directory

- [`src/frontend/`](../frontend.md)
