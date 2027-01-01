# `packages/agent-factory/src/base/spawn.ts`

Starts and stops the factory's background processes so that they survive their caller, and limits its browsers' CPU use.

A runner must keep going when the service or terminal that started it restarts. Where possible it is placed in a systemd user scope of its own, in the slice that holds all runners and agents; otherwise it is started as a plain detached process. A caller inside an agent session's read-only view of its workspace starts the runner outside that view. It also makes the factory as a whole yield a busy CPU to the user's own programs, and gives each browser command a scope with a fixed share of cores, since browsers never wait for cores.

Consumes:
- `systemd-run` and `systemctl` on PATH and a reachable user manager, all optional except for a start from a read-only view of a repository
- `/proc` for the command line and process flags of a started process
- The factory's slice names and the CPU weight reading of `control-group.ts`
- The browser slice's name and the options that limit one browser, from `machine-settings/browser-scope`
- The start of a runner outside a read-only view, from `read-only-view.ts`
- The drop-in file that `systemctl set-property --runtime` leaves under the runtime directory, to see whether the browsers' quota holds

Provides:
- A pid that is the runner's own, not that of a wrapper
- In a read-only view the runner starts outside it, in the same slice and with the same CPU weight; where a repository is mounted read-only and that fails, the start throws
- Stopping by SIGTERM, then SIGKILL after 10 seconds, with an error after 10 more
- The low CPU weight of `factory.slice`, for whoever places a unit in one of the factory's slices
- Placement of standing runners (up without work of their own) in a slice inside the agents' slice, by which the machine sampler knows them
- A command line that runs a browser command in a scope of its own in the browser slice with the quota of one browser, or the command as it is without a user manager or `systemd-run`
- A quota of 4 cores for the browser slice as a whole, held at each scoped runner start and before each browser command

Invariants:
- Only Node built-ins, `control-group.ts`, `read-only-view.ts` and `machine-settings/browser-scope`, which load nothing further at run time, are imported, because a task's runner loads this file
- A runner leads its own process group
- Setting the CPU weight or the browsers' quota never fails or delays a start, and starts no process where it holds

Facts:
- A runner's scope is started with `--expand-environment=no`: without it `systemd-run` rewrites `$` in the command's arguments
- A scope's own CPU weight only ranks it among the units of its slice: the priority against the user's programs comes from `factory.slice` alone
- A runner's scope that fails before running the command is replaced by the plain spawn when it does so within 250 ms, so the lock does not go to the dead `systemd-run`
- A browser's scope has no such replacement: when `systemd-run` fails, the browser command fails
- A scope still starting after 250 ms counts as working: falling back then would run the command twice
- A spawn returns only once the child has executed its own command or has ended, because Bun reports the start while the forked child can still show the parent's command line
- Whether the child has executed is read from the kernel's fork-without-exec flag, not from its command line, which may equal the parent's
- The browsers' quota is not read from the slice's control group: that is gone whenever no browser lives, while the property stays
- A browser stays in the scope of the command that started it and keeps that scope alive
- Stopping lists the processes again on each pass, so one that appears meanwhile is stopped too
- A `find` that keeps answering a pid read once, while a successor process took over the lock it tests, signals only the dead pid and ends in the 'does not end' error after 20 seconds
- Commands a runner starts have groups of their own: a runner ended by SIGKILL leaves them running

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/base/control-group.ts`](control-group.ts.md)
- [`packages/agent-factory/src/base/read-only-view.ts`](read-only-view.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](lock.ts.md)
- [`packages/agent-factory/src/base/machine-usage.ts`](machine-usage.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RunnerEnv`](#interface-RunnerEnv) | type | ×39 | ×112 | The environment of the runners a caller starts (`process.env` when it gives none). | `packages/agent-factory/src/base/spawn.ts:23` |
| [`onPath`](#interface-onPath) | function | ×9 | ×10 | `Bun.which` reads the PATH the process started with unless it is given the current one. | `packages/agent-factory/src/base/spawn.ts:26-28` |
| [`stopProcesses`](#interface-stopProcesses) | function | ×4 | ×4 | Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it has… | `packages/agent-factory/src/base/spawn.ts:248-267` |
| [`holdFactoryCpuWeight`](#interface-holdFactoryCpuWeight) | function | ×2 | ×2 | Makes `factory.slice` carry `RUNNER_CPU_WEIGHT` until logout; call it before placing a unit in one of its slices. | `packages/agent-factory/src/base/spawn.ts:88-91` |
| [`spawnDetached`](#interface-spawnDetached) | function | ×2 | ×2 | Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its… | `packages/agent-factory/src/base/spawn.ts:212-228` |
| [`browserScope`](#interface-browserScope) | function | ×1 | ×1 | The command line that runs `command`, which may start a browser, in a scope of its own in `BROWSER_SLICE`; the command… | `packages/agent-factory/src/base/spawn.ts:120-130` |
| [`holdBrowserCpuQuota`](#interface-holdBrowserCpuQuota) | function | ×0 | ×0 | Makes `BROWSER_SLICE` carry the quota of all browsers, under the rules of `holdFactoryCpuWeight`. | `packages/agent-factory/src/base/spawn.ts:108-111` |
| [`signalRunner`](#interface-signalRunner) | function | ×0 | ×0 | Signals a runner's process group (it leads one), else the runner alone. | `packages/agent-factory/src/base/spawn.ts:231-242` |

<a id="interface-RunnerEnv"></a>

**`RunnerEnv`** · `packages/agent-factory/src/base/spawn.ts:23` · type · ×39 files · ×112 uses

```ts
export type RunnerEnv
```

The environment of the runners a caller starts (`process.env` when it gives none).

<a id="interface-onPath"></a>

**`onPath`** · `packages/agent-factory/src/base/spawn.ts:26-28` · function · ×9 files · ×10 uses

```ts
export function onPath(binary: string): string | null
```

`Bun.which` reads the PATH the process started with unless it is given the current one.

<a id="interface-stopProcesses"></a>

**`stopProcesses`** · `packages/agent-factory/src/base/spawn.ts:248-267` · function · ×4 files · ×4 uses

```ts
export async function stopProcesses(find: () => Promise<number[]>, what: string): Promise<void>
```

Ends the runners `find` lists: SIGTERM, SIGKILL after 10 s, an error after 10 s more. Each pass signals the ones it
has not yet: a runner that appears meanwhile (a task's runner that ends pokes its wave) is stopped too.

<a id="interface-holdFactoryCpuWeight"></a>

**`holdFactoryCpuWeight`** · `packages/agent-factory/src/base/spawn.ts:88-91` · function · ×2 files · ×2 uses

```ts
export function holdFactoryCpuWeight(env: RunnerEnv = process.env, factoryGroup = sliceControlGroup(FACTORY_SLICE)): boolean
```

Makes `factory.slice` carry `RUNNER_CPU_WEIGHT` until logout; call it before placing a unit in one of its slices.
- Answers whether it had to set the weight; a weight that holds costs one file read
- Never throws or waits: the weight also reaches a slice that already runs, or that starts later

<a id="interface-spawnDetached"></a>

**`spawnDetached`** · `packages/agent-factory/src/base/spawn.ts:212-228` · function · ×2 files · ×2 uses

```ts
export async function spawnDetached(command: string[], env: RunnerEnv, logPath: string, cwd: string, slice: RunnerSlice = AGENTS_SLICE): Promise<number | undefined>
```

Starts `command` (through `runnerSpawn`) detached in `cwd` with `env`, output appended to `logPath`. Resolves with its
pid. A scoped spawn that fails before it execs the runner (`scopeFails`) is replaced by the plain one. In a read-only
view the runner starts outside it; one that cannot throws.

<a id="interface-browserScope"></a>

**`browserScope`** · `packages/agent-factory/src/base/spawn.ts:120-130` · function · ×1 files · ×1 uses

```ts
export function browserScope(command: string[]): string[]
```

The command line that runs `command`, which may start a browser, in a scope of its own in `BROWSER_SLICE`; the
command as it is without a user manager or `systemd-run`. A browser it starts stays in the scope and keeps it alive.

<a id="interface-holdBrowserCpuQuota"></a>

**`holdBrowserCpuQuota`** · `packages/agent-factory/src/base/spawn.ts:108-111` · function · ×0 files · ×0 uses

```ts
export function holdBrowserCpuQuota(env: RunnerEnv = process.env): boolean
```

Makes `BROWSER_SLICE` carry the quota of all browsers, under the rules of `holdFactoryCpuWeight`.

<a id="interface-signalRunner"></a>

**`signalRunner`** · `packages/agent-factory/src/base/spawn.ts:231-242` · function · ×0 files · ×0 uses

```ts
export function signalRunner(pid: number, signal: NodeJS.Signals): void
```

Signals a runner's process group (it leads one), else the runner alone.
