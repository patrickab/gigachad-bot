# `ts`

TypeScript source of the memory-store package: a file-based memory store, an append-only log, a tree renderer, a CLI.

This directory is the whole `memory-store` package source. The store subdirectory manages a root directory of memory files; the log subdirectory offers append-only JSON-lines logs with schemas and a generated agent tool; the render subdirectory holds pure text renderers such as the nested-bullet tree shared with the user_memory plugin and repo-map; the cli subdirectory exposes the store as an executable; the user_memory subdirectory keeps a user's memory as a tree of topic logs on top of store and log, published through its own subpath entry `memory-store/user-memory`. Shared pid lock files (Linux only, with stale-lock takeover) and common helpers (one error class, tolerant JSON-lines parsing, atomic writes) live here so store and log use the same writing safety. index.ts is the root library surface that re-exports store, log and chosen lock and util helpers; it exports nothing of user_memory.

## Boundaries

- lock.ts and util.ts must not depend on store, log, render, cli or user_memory; the subdirectories build on them
- Library consumers import only through index.ts (`memory-store`) or user_memory/index.ts (`memory-store/user-memory`); cli uses the store API

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                | Description |
| ----------------------------------- | --- |
| [`cli/`](ts/cli.md)                 | Command-line front end of the memory store: parses arguments, runs one store call, prints the result. |
| [`log/`](ts/log.md)                 | Append-only JSON-lines log primitive with typed items, schemas, optional kept fold and a generated agent tool. |
| [`render/`](ts/render.md)           | ? |
| [`store/`](ts/store.md)             | Memory store library: file format, safe paths, read-only listing and locked mutating operations on memory files. |
| [`user_memory/`](ts/user_memory.md) | The user_memory plugin: a user's memory kept as a tree of topics, each topic an append-only log of facts. |
| [`index.ts`](ts/index.ts.md)        | Library entry point: re-exports the store, log, tree renderer, page sync, lock and error utilities. |
| [`lock.ts`](ts/lock.ts.md)          | Pid lock files so only one writer process holds a lock at a time, with stale-lock takeover (Linux only). |
| [`util.ts`](ts/util.ts.md)          | Shared helpers: the one error class with its codes, ENOENT fallback, tolerant JSON-lines parsing, atomic writes. |

## Entry points

- [`ts/index.ts`](ts/index.ts.md) — Library entry of the memory-store package (`import ... from "memory-store"`)
