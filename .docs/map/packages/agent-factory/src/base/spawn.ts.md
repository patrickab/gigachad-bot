# `packages/agent-factory/src/base/spawn.ts`

Starts and stops the factory's background processes so that they survive their caller, and limits its browsers' CPU use.

A runner must keep going when the service or terminal that started it restarts. Where possible it is placed in a systemd user scope of its own, in the slice that holds all runners and agents; otherwise it is started as a plain detached process. It also makes the factory as a whole yield a busy CPU to the user's own programs, and gives each browser command a scope with a fixed share of cores, since browsers never wait for cores.

Consumes:
- `systemd-run` and `systemctl` on PATH and a reachable user manager, all optional
- `/proc` for the command line of a started process
- The slice names and the CPU weight reading of `control-group.ts`
- The drop-in file that `systemctl set-property --runtime` leaves under the runtime directory, to see whether the browsers' quota holds

Provides:
- A pid that is the runner's own, not that of a wrapper
- Stopping by SIGTERM, then SIGKILL after 10 seconds, with an error after 10 more
- The low CPU weight of `factory.slice`, for whoever places a unit in one of the factory's slices
- Placement of standing runners (up without work of their own) in a slice inside the agents' slice, by which the machine sampler knows them
- A command line that runs a browser command in a scope of 2 cores in the browser slice, or the command as it is without a user manager or `systemd-run`
- A quota of 8 cores for the browser slice as a whole, held at each scoped runner start and before each browser command

Invariants:
- Only Node built-ins and `control-group.ts`, which keeps to them too, are imported, because a task's runner loads this file
- A runner leads its own process group
- Setting the CPU weight or the browsers' quota never fails or delays a start, and starts no process where it holds

Facts:
- A scope's own CPU weight only ranks it among the units of its slice: the priority against the user's programs comes from `factory.slice` alone
- A runner's scope that fails before running the command is replaced by the plain spawn when it does so within 250 ms, so the lock does not go to the dead `systemd-run`
- A browser's scope has no such replacement: when `systemd-run` fails, the browser command fails
- A scope still starting after 250 ms counts as working: falling back then would run the command twice
- A spawn returns only once the child shows its own command line or has ended, because Bun reports the start while it can still show the parent's
- The browsers' quota is not read from the slice's control group: that is gone whenever no browser lives, while the property stays
- Without `--expand-environment=no` systemd-run rewrites `${NAME}` and `$$` in the arguments, such as text typed into a page
- A browser stays in the scope of the command that started it and keeps that scope alive
- Stopping lists the processes again on each pass, so one that appears meanwhile is stopped too
- Commands a runner starts have groups of their own: a runner ended by SIGKILL leaves them running

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](../pi/tool.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/plan/target-sync.ts`](../plan/target-sync.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/target-moved.ts`](../task/target-moved.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/sync-dependents.ts`](../workspace/sync-dependents.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RunnerEnv`](#interface-RunnerEnv) | type | ×35 | ×81 | The environment of the runners a caller starts (`process.env` when it gives none). | `packages/agent-factory/src/base/spawn.ts:20` |
| [`onPath`](#interface-onPath) | function | ×10 | ×12 | `Bun.which` reads the PATH the process started with unless it is given the current one. | `packages/agent-factory/src/base/spawn.ts:23-25` |
| [`stopProcesses`](#interface-stopProcesses) | function | ×6 | ×6 | Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it has… | `packages/agent-factory/src/base/spawn.ts:220-236` |
| [`spawnDetached`](#interface-spawnDetached) | function | ×2 | ×2 | Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its… | `packages/agent-factory/src/base/spawn.ts:188-200` |
| [`CORES_PER_BROWSER`](#interface-CORES_PER_BROWSER) | constant | ×1 | ×1 | The most cores one browser, and all browsers together, may use: their CPU quotas, and what the core budget counts. | `packages/agent-factory/src/base/spawn.ts:34` |
| [`MAX_BROWSER_CORES`](#interface-MAX_BROWSER_CORES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/spawn.ts:35` |
| [`browserScope`](#interface-browserScope) | function | ×1 | ×1 | The command line that runs `command`, which may start a browser, in a scope of its own in `BROWSER_SLICE`; the command… | `packages/agent-factory/src/base/spawn.ts:112-123` |
| [`holdFactoryCpuWeight`](#interface-holdFactoryCpuWeight) | function | ×1 | ×1 | Makes `factory.slice` carry `RUNNER_CPU_WEIGHT` until logout; call it before placing a unit in one of its slices. | `packages/agent-factory/src/base/spawn.ts:83-86` |
| [`holdBrowserCpuQuota`](#interface-holdBrowserCpuQuota) | function | ×0 | ×0 | Makes `BROWSER_SLICE` carry the quota of all browsers, under the rules of `holdFactoryCpuWeight`. | `packages/agent-factory/src/base/spawn.ts:103-106` |
| [`signalRunner`](#interface-signalRunner) | function | ×0 | ×0 | Signals a runner's process group (it leads one), else the runner alone. | `packages/agent-factory/src/base/spawn.ts:203-214` |

<a id="interface-RunnerEnv"></a>

**`RunnerEnv`** · `packages/agent-factory/src/base/spawn.ts:20` · type · ×35 files · ×81 uses

```ts
export type RunnerEnv
```

The environment of the runners a caller starts (`process.env` when it gives none).

<a id="interface-onPath"></a>

**`onPath`** · `packages/agent-factory/src/base/spawn.ts:23-25` · function · ×10 files · ×12 uses

```ts
export function onPath(binary: string): string | null
```

`Bun.which` reads the PATH the process started with unless it is given the current one.

<a id="interface-stopProcesses"></a>

**`stopProcesses`** · `packages/agent-factory/src/base/spawn.ts:220-236` · function · ×6 files · ×6 uses

```ts
export async function stopProcesses(find: () => Promise<number[]>, what: string): Promise<void>
```

Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it
has not yet: a runner that appears meanwhile (a task's runner that ends pokes its wave) is stopped too.

<a id="interface-spawnDetached"></a>

**`spawnDetached`** · `packages/agent-factory/src/base/spawn.ts:188-200` · function · ×2 files · ×2 uses

```ts
export async function spawnDetached(command: string[], env: RunnerEnv, logPath: string, cwd: string, slice: RunnerSlice = AGENTS_SLICE): Promise<number | undefined>
```

Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its
pid. A scoped spawn that fails before it execs the runner (`scopeFails`) is replaced by the plain one.

<a id="interface-CORES_PER_BROWSER"></a>

**`CORES_PER_BROWSER`** · `packages/agent-factory/src/base/spawn.ts:34` · constant · ×1 files · ×1 uses

```ts
export const CORES_PER_BROWSER
```

The most cores one browser, and all browsers together, may use: their CPU quotas, and what the core budget counts.

<a id="interface-MAX_BROWSER_CORES"></a>

**`MAX_BROWSER_CORES`** · `packages/agent-factory/src/base/spawn.ts:35` · constant · ×1 files · ×1 uses

```ts
export const MAX_BROWSER_CORES
```

<a id="interface-browserScope"></a>

**`browserScope`** · `packages/agent-factory/src/base/spawn.ts:112-123` · function · ×1 files · ×1 uses

```ts
export function browserScope(command: string[]): string[]
```

The command line that runs `command`, which may start a browser, in a scope of its own in `BROWSER_SLICE`; the
command as it is without a user manager or `systemd-run`. A browser it starts stays in the scope and keeps it alive.

<a id="interface-holdFactoryCpuWeight"></a>

**`holdFactoryCpuWeight`** · `packages/agent-factory/src/base/spawn.ts:83-86` · function · ×1 files · ×1 uses

```ts
export function holdFactoryCpuWeight(env: RunnerEnv = process.env, factoryGroup = sliceControlGroup(FACTORY_SLICE)): boolean
```

Makes `factory.slice` carry `RUNNER_CPU_WEIGHT` until logout; call it before placing a unit in one of its slices.
- Answers whether it had to set the weight; a weight that holds costs one file read
- Never throws or waits: the weight also reaches a slice that already runs, or that starts later

<a id="interface-holdBrowserCpuQuota"></a>

**`holdBrowserCpuQuota`** · `packages/agent-factory/src/base/spawn.ts:103-106` · function · ×0 files · ×0 uses

```ts
export function holdBrowserCpuQuota(env: RunnerEnv = process.env): boolean
```

Makes `BROWSER_SLICE` carry the quota of all browsers, under the rules of `holdFactoryCpuWeight`.

<a id="interface-signalRunner"></a>

**`signalRunner`** · `packages/agent-factory/src/base/spawn.ts:203-214` · function · ×0 files · ×0 uses

```ts
export function signalRunner(pid: number, signal: NodeJS.Signals): void
```

Signals a runner's process group (it leads one), else the runner alone.
