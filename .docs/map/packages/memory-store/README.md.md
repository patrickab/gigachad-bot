# `packages/memory-store/README.md`

Guide to memory-store, the file-based memory for agents: terms, command line, library and the plugins built on it.

It defines the package's vocabulary (memory store, fact, document, log) and documents the behaviour callers depend on, from the command's exit codes to the library's failure codes. It also covers the slot pool, changelog, explorations (checked findings about a repository, those agents report while working, and what the app's Findings panel reads of them) and user memory. The repository map has a guide of its own, `ts/repo_map/README.md`, which this one links to.

Provides:
- The reference for the `memory-store` command and for the root, slot-pool, changelog, exploration and user-memory entries of the library
- A suggested system prompt for agents that use the store

Facts:
- It must be updated by hand with the command's usage text, the library's exports, the error codes and the sections of the exploration report
- The home of the fields and write rules of exploration findings is `ts/exploration/records.ts`; the guide restates what a finder fills in, `boundary`, and that findings in an older format read in the present shape
- It describes two ways to depend on the package: as a workspace package, and pinned from GitHub by commit
- In a test run the real memory root is refused, so tests must pass a root of their own
- A repository's `CHANGELOG.md` only gets entries inserted and is never rebuilt from the log, since a clone on another machine has no log

## Directory

- [`packages/memory-store/`](../memory-store.md)
