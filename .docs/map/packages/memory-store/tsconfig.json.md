# `packages/memory-store/tsconfig.json`

Type-check settings for memory-store and the web page of its explorer app.

Consumes:
- Bun's type definitions

Provides:
- The strict type check behind the package's `types` script; nothing is emitted

Facts:
- The desktop app's page scripts are checked here too, although mise bundles them separately
- The repository map's analysis fixtures are excluded from the check
- Imports carry their `.ts` extension

## Directory

- [`packages/memory-store/`](../memory-store.md)
