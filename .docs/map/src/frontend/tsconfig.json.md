# `src/frontend/tsconfig.json`

TypeScript settings of the web frontend, including the import aliases for in-repo packages.

Consumes:
- Route types Next generates under `.next`
- harness-bridge's contract file and the diagram service's wire types (src/c4/wire.ts), both outside the frontend folder, through the aliases `harness-bridge/contract` and `c4/wire`

Provides:
- The `@/` alias for the frontend root and aliases for the chat UI, ambient, factory answer code, harness-bridge's contract types and the diagram service's wire types

Invariants:
- An alias whose code is used at run time also goes into `vitest.config.ts`
- `harness-bridge/contract` and `c4/wire` are for `import type` only: the test config has no alias for them

Facts:
- The `agent-factory/*` aliases resolve to copies in `lib/factory-answers`, not to the factory package
- TypeScript only checks here; it emits no JavaScript, just the git-ignored `.tsbuildinfo` cache of incremental checks

## Directory

- [`src/frontend/`](../frontend.md)
