# `package.json`

Package manifest: declares the library entry, the repo-map command, scripts and dependencies.

Consumes:
- memory-store from GitHub, pinned by commit
- web-tree-sitter and tree-sitter-wasms at fixed versions

Provides:
- Library entry `.` -> ts/index.ts
- `bin` repo-map -> ts/cli.ts
- Scripts `test` (bun test) and `types` (tsc --noEmit)

Invariants:
- The grammar package versions are part of the parse cache key (ts/analysis/cache.ts), so a changed version invalidates cached extractions

Facts:
- Private package, ESM (`type: module`)
- TypeScript is executed directly by Bun, no build step

## Directory

- [`.`](../module-map.md)
