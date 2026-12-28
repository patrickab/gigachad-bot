# `packages/agent-factory/tsconfig.json`

TypeScript settings for type-checking the agent factory's source, its scripts and the code in the root's `agents/`.

Consumes:
- The Bun type definitions, the only ambient types loaded

Provides:
- Strict type checking of `src/`, `scripts/` and the TypeScript files under the repository root's `agents/` for the package's types script

State:
- The last check's result in the root's `node_modules/.cache/agent-factory.tsbuildinfo`, from which the next check starts

Facts:
- It emits no JavaScript: the package's entries point directly at the `.ts` files
- Imports name the `.ts` extension, which needs the setting that allows it together with no emit

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
