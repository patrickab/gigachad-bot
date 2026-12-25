# `src/frontend/tsconfig.json`

TypeScript settings of the web frontend, including the import aliases for in-repo packages.

Consumes:
- Route types Next generates under `.next`
- harness-bridge's contract file outside the frontend folder, through the alias `harness-bridge/contract`

Provides:
- The `@/` alias for the frontend root and aliases for the chat UI, ambient, factory answer code and harness-bridge's contract types

Invariants:
- An alias whose code is used at run time also goes into `vitest.config.ts`
- `harness-bridge/contract` is for `import type` only: no bundler or test alias resolves it

Facts:
- `agent-factory/answers` and `agent-factory/answer-samples` resolve to copies in `lib/factory-answers`, not to the factory package
- TypeScript only checks here; it emits no JavaScript, just the git-ignored `.tsbuildinfo` cache of incremental checks

## Directory

- [`src/frontend/`](../frontend.md)
