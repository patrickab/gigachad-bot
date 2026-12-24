# `packages/memory-store/ts/repo_map/cli.ts`

Entry point of the `repo-map` command: picks the subcommand to run, or opens the map viewer.
Entry: The `repo-map` command line

Everything a person or script does with the repository map from a shell starts here: print the writing rules, fill the map, render it as files, ask which tests a change affects, or browse it. It hands the arguments to one command module and turns its result into the exit code.

Consumes:
- Command modules that each take the remaining arguments and answer an exit code

Provides:
- One failure form for all commands: exit 1 with `repo-map: <message>` on stderr
- The same command line as a function that answers the exit code, which the tests call without starting a process

Invariants:
- Command modules are loaded only when chosen, so no subcommand loads the viewer
- A command module writes to stdout only once its whole output is computed, so a failure leaves stdout empty
- Importing the file runs no command: only the file the process was started with does, also when started through a symlink

Facts:
- Any first argument that is not a reserved subcommand goes to the viewer as a repository name or path, so a mistyped subcommand is reported as an unknown repository
- Usage errors (exit 2) are detected and reported by each command module, not here
- The exit code is set without ending the process, so pending output still finishes

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/cli/affected-tests.ts`](cli/affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/cli/guidance.ts`](cli/guidance.ts.md)
- [`packages/memory-store/ts/repo_map/cli/populate.ts`](cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/cli/render.ts`](cli/render.ts.md)
- [`packages/memory-store/ts/repo_map/cli/visualize.ts`](cli/visualize.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/test-support.ts`](cli/test-support.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runCommandLine`](#interface-runCommandLine) | function | ×1 | ×1 | Run the command line `args` and answer its exit code; a failure is reported on stderr. | `packages/memory-store/ts/repo_map/cli.ts:40-48` |

<a id="interface-runCommandLine"></a>

**`runCommandLine`** · `packages/memory-store/ts/repo_map/cli.ts:40-48` · function · ×1 files · ×1 uses

```ts
export async function runCommandLine(args: readonly string[]): Promise<number>
```

Run the command line `args` and answer its exit code; a failure is reported on stderr.
