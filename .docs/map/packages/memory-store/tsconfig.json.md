# `packages/memory-store/tsconfig.json`

Type-check settings for memory-store and the web page of its explorer app.

Consumes:
- Bun's type definitions

Provides:
- The strict type check behind the package's `types` script; no JavaScript is emitted

State:
- The last check's result in the root's `node_modules/.cache/memory-store.tsbuildinfo`, from which the next check starts

Facts:
- The desktop app's page scripts are checked here too, although mise bundles them separately
- The repository map's analysis fixtures are excluded from the check
- Imports carry their `.ts` extension

## Directory

- [`packages/memory-store/`](../memory-store.md)
