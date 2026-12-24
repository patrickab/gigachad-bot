# `packages/memory-store/ts/repo_map/analysis/worker.ts`

The program each parsing worker thread runs: it parses the files the pool sends and returns the results.
Entry: Parse worker thread, started by the worker pool

Consumes:
- Messages with a path and content from the worker pool, which also owns the protocol

Provides:
- The same extraction a file gets on the calling thread, its language found by path in the same way

Invariants:
- Bun loads it from disk by its path relative to the pool: moving or bundling it breaks the workers without a compile error

Facts:
- Nothing imports it statically, so it looks unused to an import search
- A file without a known language is an error here, since the pool sends only files with a grammar

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](languages/index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](pool.ts.md)
