# `ts/cli.ts`

The `repo-map` command: dispatches guidance, render and affected-tests, else starts the viewer.
Entry: The repo-map command line

Each command lives in ts/cli/ and is loaded by dynamic import only, so no subcommand loads the viewer. A rejected run prints `repo-map: <message>` and exits 1; usage errors (exit 2) are the command modules' own.

Consumes:
- ts/cli/guidance.ts, ts/cli/render.ts, ts/cli/affected-tests.ts and ts/cli/visualize.ts, each exporting run(args)

Provides:
- The executable declared as `bin` in package.json

Invariants:
- Reserved first arguments are exactly the keys of the subcommand table; everything else is a viewer repository argument
- stdout stays empty on failure

## Directory

- [`ts/`](../ts.md)

## Imports

- [`ts/cli/affected-tests.ts`](cli/affected-tests.ts.md)
- [`ts/cli/guidance.ts`](cli/guidance.ts.md)
- [`ts/cli/render.ts`](cli/render.ts.md)
- [`ts/cli/visualize.ts`](cli/visualize.ts.md)
