# `packages/memory-store/ts/repo_map/cli.ts`

Entry point of the `repo-map` command: picks the subcommand to run, or opens the map viewer.
Entry: The `repo-map` command line

Everything a person or script does with the repository map from a shell starts here: print the writing rules, fill the map, render it as files, ask which tests a change affects, or browse it. It hands the arguments to one command module and turns its result into the exit code.

Consumes:
- Command modules that each take the remaining arguments and answer an exit code

Provides:
- One failure form for a command that rejects: exit 1 with `repo-map: <message>` on stderr; `populate` catches its own failures and reports them as `repo-map populate: <message>` with exit 1 or 2
- The same command line as a function that answers the exit code, which the tests call without starting a process

Invariants:
- Command modules are loaded only when chosen, so no subcommand loads the viewer's server or page; `render` and `affected-tests` do load the viewer's graph module, for its rule on repositories that are not available
- `guidance`, `render` and `affected-tests` write to stdout once their whole output is computed, so a failure before that leaves stdout empty; the viewer prints its URL before it serves, and a `populate` run that ends incomplete prints its report and exits 1
- Importing the file runs no command: only the file the process was started with does, also when started through a symlink

Facts:
- Any first argument that is not a reserved subcommand goes to the viewer, as a flag or as a repository name or path, so a mistyped subcommand alone is reported as an unknown repository and one followed by a further argument as a usage error of the viewer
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
