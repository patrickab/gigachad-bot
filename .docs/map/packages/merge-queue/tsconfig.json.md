# `packages/merge-queue/tsconfig.json`

TypeScript type-check settings of the merge-queue package.

Consumes:
- Bun's type declarations

Provides:
- Strict type checking of `src` and `test` without emitting files

Facts:
- Imports with the `.ts` extension are allowed, as the sources write them
- The incremental build info is kept in the root `node_modules/.cache`

## Directory

- [`packages/merge-queue/`](../merge-queue.md)
