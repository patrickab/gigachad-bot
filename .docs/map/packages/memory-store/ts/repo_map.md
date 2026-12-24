# `packages/memory-store/ts/repo_map`

?

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`analysis/`](repo_map/analysis.md)                  | ? |
| [`cli/`](repo_map/cli.md)                            | ? |
| [`deploy/`](repo_map/deploy.md)                      | ? |
| [`module-map/`](repo_map/module-map.md)              | ? |
| [`notes/`](repo_map/notes.md)                        | ? |
| [`pages/`](repo_map/pages.md)                        | ? |
| [`populate/`](repo_map/populate.md)                  | ? |
| [`render/`](repo_map/render.md)                      | ? |
| [`views/`](repo_map/views.md)                        | ? |
| [`visualize/`](repo_map/visualize.md)                | ? |
| [`DECISIONS.md`](repo_map/DECISIONS.md.md)           | Generated log of design decisions for the repository map, the memory store and the agent factory, with reasons. |
| [`README.md`](repo_map/README.md.md)                 | Reference manual of the repository map: storage, note and overview rules, library, commands, viewer and setup. |
| [`affected-tests.ts`](repo_map/affected-tests.ts.md) | Decides which test files a set of changed files can affect, or answers that all tests must run and why. |
| [`cli.ts`](repo_map/cli.ts.md)                       | Entry point of the `repo-map` command: picks the subcommand to run, or opens the map viewer. |
| [`git.ts`](repo_map/git.ts.md)                       | All git access of the repository map: lists files, reads them at a commit and finds what changed. |
| [`index.ts`](repo_map/index.ts.md)                   | Public library surface of the repository map: what other packages can import from it. |
| [`store.ts`](repo_map/store.ts.md)                   | Finds where a repository's map is stored, remembers which repositories have one and reads its logs safely. |
| [`types.ts`](repo_map/types.ts.md)                   | Shared data shapes of directory pages and overviews, and the error type the whole repository map throws. |

## Entry points

- [`packages/memory-store/ts/repo_map/cli.ts`](repo_map/cli.ts.md) — The `repo-map` command line

## Imports from

- [`packages/memory-store/ts/`](../ts.md)
