# `packages/agent-factory/tsconfig.json`

TypeScript settings for type-checking the agent factory's source and scripts.

Consumes:
- The Bun type definitions, the only ambient types loaded

Provides:
- Strict type checking of `src/` and `scripts/` for the package's types script

Facts:
- It emits nothing: the package's entries point directly at the `.ts` files
- Imports name the `.ts` extension, which needs the setting that allows it together with no emit

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
