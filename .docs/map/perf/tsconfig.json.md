# `perf/tsconfig.json`

TypeScript type-check settings for the TypeScript files directly in `perf/`.

Consumes:
- Bun's types

Provides:
- A strict, emit-free check of `perf/*.ts`

Facts:
- The include pattern covers top-level files only; the incremental build info goes to the root's `node_modules/.cache`

## Directory

- [`perf/`](../perf.md)
