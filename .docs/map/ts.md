# `ts`

TypeScript source of the memory-store package: a file-based memory store, an append-only log primitive, and a CLI.

This directory is the whole `memory-store` package source. The store subdirectory manages a root directory of memory files; the log subdirectory offers append-only JSON-lines logs with schemas and a generated agent tool; the cli subdirectory exposes the store as an executable. Shared pid lock files (Linux only, with stale-lock takeover) and common helpers (one error class, tolerant JSON-lines parsing, atomic writes) live here so store and log use the same writing safety. index.ts is the single public library surface that re-exports store, log and chosen lock and util helpers.

## Boundaries

- lock.ts and util.ts must not depend on store, log or cli; both subdirectories build on them
- Library consumers import only through index.ts; cli uses the store API

## Parent

- [`.`](../module-map.md)

## Contents

| Name                         | Description |
| ---------------------------- | --- |
| [`cli/`](ts/cli.md)          | Command-line front end of the memory store: parses arguments, runs one store call, prints the result. |
| [`log/`](ts/log.md)          | Append-only JSON-lines log primitive with typed items, schemas, optional kept fold and a generated agent tool. |
| [`store/`](ts/store.md)      | Memory store library: file format, safe paths, read-only listing and locked mutating operations on memory files. |
| [`index.ts`](ts/index.ts.md) | Library entry point: re-exports the store, log, lock and error utilities. |
| [`lock.ts`](ts/lock.ts.md)   | Pid lock files so only one writer process holds a lock at a time, with stale-lock takeover (Linux only). |
| [`util.ts`](ts/util.ts.md)   | Shared helpers: the one error class with its codes, ENOENT fallback, tolerant JSON-lines parsing, atomic writes. |

## Entry points

- [`ts/index.ts`](ts/index.ts.md) — Library entry of the memory-store package (`import ... from "memory-store"`)
