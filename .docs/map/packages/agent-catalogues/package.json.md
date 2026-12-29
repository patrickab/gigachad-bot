# `packages/agent-catalogues/package.json`

Package manifest of agent-catalogues: its single entry, its type check and test scripts and its dependencies.

Consumes:
- The workspace package `harness-bridge`, its one runtime dependency
- The TypeScript 7 compiler of the repository root's `node_modules`, for the type check

Provides:
- The package's one importable entry, `src/index.ts`
- The `types` and `test` scripts

## Directory

- [`packages/agent-catalogues/`](../agent-catalogues.md)
