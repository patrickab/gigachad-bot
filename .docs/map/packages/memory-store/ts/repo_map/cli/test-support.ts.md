# `packages/memory-store/ts/repo_map/cli/test-support.ts`

Test helpers that run the `repo-map` command, as a separate process or inside the test, and capture its output.

Running inside the test's process is the cheap way to test what a command answers. A run as a process of its own is what shows the entry, the exit code and the real output streams.

Consumes:
- The command line of repo-map, as a script and as a function that answers an exit code

Provides:
- Exit code, stdout and stderr of one call in the same form for both ways

Invariants:
- After an in-process run, the working directory, exit code, named environment variables and output streams are as before, also when the command throws

Facts:
- An in-process run changes process-wide state (working directory, environment, stdout, stderr) while it lasts, so two at once would mix
- A command that serves until a signal has to be run as a process
- A process that ended without an exit code is reported as -1

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CLI_PATH`](#interface-CLI_PATH) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/test-support.ts:9` |
| [`CommandRun`](#interface-CommandRun) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/test-support.ts:11-15` |
| [`runCommandInProcess`](#interface-runCommandInProcess) | function | ×0 | ×0 | `cwd` and `environment` hold for this call only. | `packages/memory-store/ts/repo_map/cli/test-support.ts:23-48` |
| [`runCommandProcess`](#interface-runCommandProcess) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/test-support.ts:17-20` |

<a id="interface-CLI_PATH"></a>

**`CLI_PATH`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:9` · constant · ×0 files · ×0 uses

```ts
export const CLI_PATH
```

<a id="interface-CommandRun"></a>

**`CommandRun`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:11-15` · interface · ×0 files · ×0 uses

```ts
export interface CommandRun
```

<a id="interface-runCommandInProcess"></a>

**`runCommandInProcess`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:23-48` · function · ×0 files · ×0 uses

```ts
export async function runCommandInProcess(
  args: readonly string[],
  cwd: string,
  environment: Record<string, string>,
): Promise<CommandRun>
```

`cwd` and `environment` hold for this call only.

<a id="interface-runCommandProcess"></a>

**`runCommandProcess`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:17-20` · function · ×0 files · ×0 uses

```ts
export function runCommandProcess(args: readonly string[], cwd: string, environment: Record<string, string>): CommandRun
```
