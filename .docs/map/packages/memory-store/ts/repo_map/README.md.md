# `packages/memory-store/ts/repo_map/README.md`

Reference manual of the repository map: storage, note and overview rules, library, commands, viewer and setup.

The one place that explains how the repository map behaves as a whole: what a file note and a directory overview are, when they count as stale, how they are stored and how to read, write, render and browse them. It also holds the operating instructions: running the viewer as a service on the private network, building the Linux desktop app, filling the map with agents and having them explore the code for findings.

Consumes:
- Contracts kept in the memory store under `run/contract/` (pages, views, render, repositories, interfaces, viewer, narrow reads and batch write), which own the exact shapes it describes

Provides:
- The rules for the states unexplored, current, stale and check, and for notes that follow a moved file
- The rule for which version of a note a checkout reads and confirms, since all worktrees share one store
- Which read opens which note logs, overview logs and source, and so which read a damaged log fails
- When the viewer's server rereads a repository and how often an open page fetches
- Command line usage with exit codes, and the error codes each operation throws
- How to try, run, continue and read an exploration of the code
- The measured reasoning behind parallel parsing and the parse cache, needed before changing either
- Install, update and hand-check steps for the explorer service and the desktop app

Facts:
- It contradicts the type definitions on where-to-change rows: it says they appear in an overview's text, while the comments in `types.ts` say they never do
- Paths written as `ts/git.ts` or `ts/analysis/` mean files below `packages/memory-store/ts/repo_map/`, not below the package's own `ts/`
- In a test run (`NODE_ENV=test`) the memory store refuses its real root, so examples need `root` or `MEMORY_STORE_ROOT`
- A test selected by the affected-tests answer is no replacement for a full run: run-time imports and tests that reach code over HTTP, a database or a subprocess are not seen

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
