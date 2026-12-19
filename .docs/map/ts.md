# `ts`

TypeScript source of repo-map: a library and CLI that stores, reads, renders and visualizes a repository's map.

Holds the package's public library entry, the repo-map command line and the shared git, store and type modules. Subdirectories split the work: code analysis, notes and overview pages, derived views, markdown rendering and the browser viewer. The library entry never loads the viewer, and each CLI subcommand is loaded only when run.

## Boundaries

- The library entry (index.ts) must not export or load the viewer
- Only git.ts starts git processes

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`analysis/`](ts/analysis.md)                  | Parses source files into definitions, resolved imports, re-exports and name uses, with a disk cache of parse results. |
| [`cli/`](ts/cli.md)                            | Implements the repo-map command-line subcommands: viewer, render, affected-tests and guidance. |
| [`module-map/`](ts/module-map.md)              | Computes the repository's module tree and renders it as the module map text, one summary line per directory and file. |
| [`notes/`](ts/notes.md)                        | Reads, writes and versions per-file notes, decides their state, and reads a repository's whole map as one snapshot. |
| [`pages/`](ts/pages.md)                        | Reads and writes directory pages: overviews stored as versioned logs, with stale reasons and markdown rendering. |
| [`render/`](ts/render.md)                      | Renders a repository's map as markdown pages (module-map.md and map/...) into an output directory, default .docs |
| [`views/`](ts/views.md)                        | Builds and renders the repository index and the directory and file views at summary, description or full detail. |
| [`visualize/`](ts/visualize.md)                | The map viewer: a local web server and browser client showing a repository's map as a graph, plus a static export. |
| [`affected-tests.ts`](ts/affected-tests.ts.md) | Decides which test files a set of changed paths can affect, or answers `all` with one reason. |
| [`cli.ts`](ts/cli.ts.md)                       | The `repo-map` command: dispatches guidance, render and affected-tests, else starts the viewer. |
| [`git.ts`](ts/git.ts.md)                       | The only code that starts git processes: tracked files, commit contents, changes since a commit and checkout names. |
| [`index.ts`](ts/index.ts.md)                   | The package entry of repo-map: re-exports its public read, write, render and query functions and types. |
| [`store.ts`](ts/store.ts.md)                   | Locates a repository's repo-map store, lists known repositories and gives the checked read of store logs. |
| [`types.ts`](ts/types.ts.md)                   | Shared data shapes of directory pages and overviews, store options, and the RepoMapError class. |

## Entry points

- [`ts/cli.ts`](ts/cli.ts.md) — The repo-map command line
