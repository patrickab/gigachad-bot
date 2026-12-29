# `perf/package.json`

Makes the TypeScript performance recorder importable as the workspace package `perf`, with its type check.

Consumes:
- The root's TypeScript 7 compiler for its `types` script

Provides:
- The import `perf`, which resolves to `recorder.ts` and is used by genai-host and harness-bridge

## Directory

- [`perf/`](../perf.md)
