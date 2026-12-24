# `src/frontend/tsconfig.json`

TypeScript settings of the web frontend, including the import aliases for in-repo packages.

Consumes:
- Route types Next generates under `.next`

Provides:
- The `@/` alias for the frontend root and aliases for the chat UI, ambient and factory answer code

Invariants:
- The path aliases match those in `vitest.config.ts`; a new alias goes into both

Facts:
- `agent-factory/answers` and `agent-factory/answer-samples` resolve to copies in `lib/factory-answers`, not to the factory package
- TypeScript only checks here; it emits no JavaScript, just the git-ignored `.tsbuildinfo` cache of incremental checks

## Directory

- [`src/frontend/`](../frontend.md)
