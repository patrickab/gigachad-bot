# `ts/cli`

Implements the repo-map command-line subcommands: viewer, render, affected-tests and guidance.

Each subcommand is loaded by dynamic import from the top-level CLI, so one command never loads another's code. A shared resolver selects the repository for the viewer, render and affected-tests commands by one rule.

## Boundaries

- Imported only by the top-level ts/cli.ts; nothing else depends on it

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`affected-tests.ts`](cli/affected-tests.ts.md) | The `repo-map affected-tests` command: prints which test files changed paths can affect. |
| [`guidance.ts`](cli/guidance.ts.md)             | The `repo-map guidance` command: prints the instructions a note writer of the repository receives. |
| [`render.ts`](cli/render.ts.md)                 | The `repo-map render` command: writes a repository's map as markdown files and lists what changed. |
| [`repository.ts`](cli/repository.ts.md)         | Resolves a command's repository argument (a known name or a directory) to its store and checkout. |
| [`visualize.ts`](cli/visualize.ts.md)           | The default `repo-map` command: serves the map viewer or exports a static copy of it. |

## Imports from

- [`ts/`](../ts.md)
- [`ts/notes/`](notes.md)
- [`ts/render/`](render.md)
- [`ts/visualize/`](visualize.md)

## Imported by

- [`ts/`](../ts.md)
