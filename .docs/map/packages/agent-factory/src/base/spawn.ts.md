# `packages/agent-factory/src/base/spawn.ts`

The detached spawn of a factory runner, in its own process group, its output appended to a log file.

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](../pi/tool.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](../plan/target-sync.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](../workspace/sync-dependents.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RunnerEnv`](#interface-RunnerEnv) | type | ×33 | ×75 | The environment of the runners a caller starts (`process.env` when it gives none). | `packages/agent-factory/src/base/spawn.ts:12` |
| [`onPath`](#interface-onPath) | function | ×8 | ×11 | `Bun.which` reads the PATH the process started with unless it is given the current one. | `packages/agent-factory/src/base/spawn.ts:15-17` |
| [`stopProcesses`](#interface-stopProcesses) | function | ×6 | ×6 | Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it has… | `packages/agent-factory/src/base/spawn.ts:126-142` |
| [`spawnDetached`](#interface-spawnDetached) | function | ×2 | ×2 | Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its… | `packages/agent-factory/src/base/spawn.ts:99-106` |
| [`signalRunner`](#interface-signalRunner) | function | ×0 | ×0 | Signals a runner's process group (it leads one), else the runner alone. | `packages/agent-factory/src/base/spawn.ts:109-120` |

<a id="interface-RunnerEnv"></a>

**`RunnerEnv`** · `packages/agent-factory/src/base/spawn.ts:12` · type · ×33 files · ×75 uses

```ts
export type RunnerEnv
```

The environment of the runners a caller starts (`process.env` when it gives none).

<a id="interface-onPath"></a>

**`onPath`** · `packages/agent-factory/src/base/spawn.ts:15-17` · function · ×8 files · ×11 uses

```ts
export function onPath(binary: string): string | null
```

`Bun.which` reads the PATH the process started with unless it is given the current one.

<a id="interface-stopProcesses"></a>

**`stopProcesses`** · `packages/agent-factory/src/base/spawn.ts:126-142` · function · ×6 files · ×6 uses

```ts
export async function stopProcesses(find: () => Promise<number[]>, what: string): Promise<void>
```

Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it
has not yet: a runner that appears meanwhile (a task's runner that ends pokes its wave) is stopped too.

<a id="interface-spawnDetached"></a>

**`spawnDetached`** · `packages/agent-factory/src/base/spawn.ts:99-106` · function · ×2 files · ×2 uses

```ts
export async function spawnDetached(command: string[], env: RunnerEnv, logPath: string, cwd: string): Promise<number | undefined>
```

Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its
pid. A scoped spawn that fails before it execs the runner (`scopeFails`) is replaced by the plain one.

<a id="interface-signalRunner"></a>

**`signalRunner`** · `packages/agent-factory/src/base/spawn.ts:109-120` · function · ×0 files · ×0 uses

```ts
export function signalRunner(pid: number, signal: NodeJS.Signals): void
```

Signals a runner's process group (it leads one), else the runner alone.
