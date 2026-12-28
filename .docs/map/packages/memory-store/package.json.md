# `packages/memory-store/package.json`

Package manifest of memory-store: its two commands, seven library entries, scripts and dependencies.

Consumes:
- The tree-sitter runtime and its prebuilt language grammars
- The workspace package `agent-definitions`, for the contracts agents answer by

Provides:
- The commands `memory-store` and `repo-map`
- The imports `memory-store`, `memory-store/user-memory`, `memory-store/changelog`, `memory-store/exploration`, `memory-store/report-finding`, `memory-store/repo-map` and `memory-store/slot-pool`; no other path is importable from outside
- `bun test` and the type check as scripts

Facts:
- Commands and entries point at TypeScript sources, so there is no build step and Bun must run them
- `web-tree-sitter` and `@vscode/tree-sitter-wasm` are pinned to exact versions
- `agent-definitions` is a `workspace:*` dependency, resolved inside the root bun workspace

## Directory

- [`packages/memory-store/`](../memory-store.md)
