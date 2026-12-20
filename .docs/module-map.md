# Module map

Root of the memory-store Bun package: a file-based memory store for agents with a CLI and library, plus config and docs.

This repository packages `memory-store`, a file-based memory for agents (JSON fact memories, markdown documents and append-only JSON-lines logs under a root folder). It is used through the `memory-store` CLI or as a Bun/TypeScript library. All source lives in `ts/`; the root holds the package manifest, type-check config, the agent-factory build configuration (install hooks, type and test gates), the user README and a long decision log from the agent factory.

## Boundaries

- Root files hold configuration and docs only; source code belongs in ts/
- package.json bin and export point into ts/ (ts/cli/main.ts, ts/index.ts)

## Tree

```text
.
├── .gitignore          Git ignore list for factory run output and installed dependencies.
├── DECISIONS.md        Long log of design decisions of the agent factory and memory-store, rendered from a brainstorm.
├── README.md           User guide of memory-store: terms, install, CLI, library API, error codes and a suggested agent prompt.
├── bun.lock            ?
├── factory.yaml        Agent-factory configuration: install hooks and the type and test gates for this repository.
├── package.json        Package manifest of the private memory-store Bun package: bin, library export and scripts.
├── ts/                 TypeScript source of the memory-store package: a file-based memory store, an append-only log primitive, and a CLI.
│   ├── cli/            Command-line front end of the memory store: parses arguments, runs one store call, prints the result.
│   │   └── main.ts     The `memory-store` command line: parses arguments, runs one store call and prints the result.
│   ├── index.ts        Library entry point: re-exports the store, log, lock and error utilities.
│   ├── lock.ts         Pid lock files so only one writer process holds a lock at a time, with stale-lock takeover (Linux only).
│   ├── log/            Append-only JSON-lines log primitive with typed items, schemas, optional kept fold and a generated agent tool.
│   │   ├── index.ts    Log surface: re-exports everything of the records module.
│   │   └── records.ts  The log primitive: append-only JSON-lines logs of typed items with schemas, optional kept fold, and an agent tool.
│   ├── store/          Memory store library: file format, safe paths, read-only listing and locked mutating operations on memory files.
│   │   ├── index.ts    Store surface: the public exports of the memory store API.
│   │   ├── memory.ts   The memory file format: strict loading, stable dump, active facts, ids and timestamps.
│   │   ├── paths.ts    Path validation and resolution: root choice, safe segments, memory_store marker, declared directories.
│   │   ├── read.ts     Read-only listing and reading of memory_stores, memories and documents, with text rendering.
│   │   └── write.ts    Mutating store operations: create a memory_store and apply batches of fact, description and document ops.
│   └── util.ts         Shared helpers: the one error class with its codes, ENOENT fallback, tolerant JSON-lines parsing, atomic writes.
└── tsconfig.json       TypeScript configuration for type checking only, in strict mode with Bun types.
```

## Entry points

- [`ts/cli/main.ts`](map/ts/cli/main.ts.md) — The `memory-store` CLI (package bin, `bun ts/cli/main.ts`)
- [`ts/index.ts`](map/ts/index.ts.md) — Library entry of the memory-store package (`import ... from "memory-store"`)

## Pages

- [`.gitignore`](map/.gitignore.md)
- [`DECISIONS.md`](map/DECISIONS.md.md)
- [`README.md`](map/README.md.md)
- [`bun.lock`](map/bun.lock.md)
- [`factory.yaml`](map/factory.yaml.md)
- [`package.json`](map/package.json.md)
- [`ts/`](map/ts.md)
- [`tsconfig.json`](map/tsconfig.json.md)
