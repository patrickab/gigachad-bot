# `packages/memory-store/package.json`

Package manifest of memory-store: its two commands, five library entries, scripts and dependencies.

Consumes:
- The tree-sitter runtime and its prebuilt language grammars

Provides:
- The commands `memory-store` and `repo-map`
- The imports `memory-store`, `memory-store/user-memory`, `memory-store/changelog`, `memory-store/exploration` and `memory-store/repo-map`; no other path is importable from outside
- `bun test` and the type check as scripts

Facts:
- Commands and entries point at TypeScript sources, so there is no build step and Bun must run them
- `web-tree-sitter` and `@vscode/tree-sitter-wasm` are pinned to exact versions

## Directory

- [`packages/memory-store/`](../memory-store.md)
