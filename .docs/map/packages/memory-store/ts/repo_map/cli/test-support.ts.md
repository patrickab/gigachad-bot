# `packages/memory-store/ts/repo_map/cli/test-support.ts`

Shared test helpers of the command repo-map: run ../cli.ts as a process of its own, or within the test's process.

## Directory

- [`packages/memory-store/ts/repo_map/cli/`](../cli.md)

## Imports

- [`packages/memory-store/ts/repo_map/cli.ts`](../cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CLI_PATH`](#interface-CLI_PATH) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/test-support.ts:12` |
| [`CommandRun`](#interface-CommandRun) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/cli/test-support.ts:14-18` |
| [`runCommandInProcess`](#interface-runCommandInProcess) | function | ×0 | ×0 | Run `repo-map &lt;args>` within this process, its working directory and `environment` in place for the call only. | `packages/memory-store/ts/repo_map/cli/test-support.ts:27-52` |
| [`runCommandProcess`](#interface-runCommandProcess) | function | ×0 | ×0 | Run `repo-map &lt;args>` as a process in `cwd`, with `environment` over the test's own. | `packages/memory-store/ts/repo_map/cli/test-support.ts:21-24` |

<a id="interface-CLI_PATH"></a>

**`CLI_PATH`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:12` · constant · ×0 files · ×0 uses

```ts
export const CLI_PATH
```

<a id="interface-CommandRun"></a>

**`CommandRun`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:14-18` · interface · ×0 files · ×0 uses

```ts
export interface CommandRun
```

<a id="interface-runCommandInProcess"></a>

**`runCommandInProcess`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:27-52` · function · ×0 files · ×0 uses

```ts
export async function runCommandInProcess(
  args: readonly string[],
  cwd: string,
  environment: Record<string, string>,
): Promise<CommandRun>
```

Run `repo-map <args>` within this process, its working directory and `environment` in place for the call only.

<a id="interface-runCommandProcess"></a>

**`runCommandProcess`** · `packages/memory-store/ts/repo_map/cli/test-support.ts:21-24` · function · ×0 files · ×0 uses

```ts
export function runCommandProcess(args: readonly string[], cwd: string, environment: Record<string, string>): CommandRun
```

Run `repo-map <args>` as a process in `cwd`, with `environment` over the test's own.
