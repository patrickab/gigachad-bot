# `packages/memory-store/ts/repo_map/cli`

The subcommands of the `repo-map` command line tool: view, render and populate a map, or list affected tests.

Each command parses its arguments, calls the repo-map module that does the work, and turns the outcome into output and an exit code; a usage error exits with 2. The viewer, render, affected-tests and populate commands share one rule for which repository a name or path means. The permanent explorer service runs the same viewer command a person starts by hand.

## Boundaries

- Commands hold no map logic: selection, rendering, populating and serving belong to the modules they call
- The map viewer's server, page assets and export are loaded only when its command runs; render, affected-tests and populate load just its `visualize/graph.ts`, through `repository.ts`
- Outside tests, only repo-map's top-level code imports from this directory

## Where to change

- Change how the viewer, render, affected-tests and populate commands understand a repository name or path: `packages/memory-store/ts/repo_map/cli/repository.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`affected-tests.ts`](cli/affected-tests.ts.md) | The `repo-map affected-tests` command: prints which test files a set of changed files can affect. |
| [`guidance.ts`](cli/guidance.ts.md)             | The `repo-map guidance` command: prints the instructions someone writing map notes for a repository receives. |
| [`populate.ts`](cli/populate.ts.md)             | The `repo-map populate` command: has agents write and check the map's pages and, on request, explore the code. |
| [`render.ts`](cli/render.ts.md)                 | The `repo-map render` command: writes a repository's map as markdown files. |
| [`repository.ts`](cli/repository.ts.md)         | Decides which repository a repo-map command means when given a name or a path. |
| [`test-support.ts`](cli/test-support.ts.md)     | Test helpers that run the `repo-map` command, as a separate process or inside the test, and capture its output. |
| [`visualize.ts`](cli/visualize.ts.md)           | The default `repo-map` command: serves the map viewer in the browser or exports it as a static copy. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/explore/`](explore.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/visualize/`](visualize.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
