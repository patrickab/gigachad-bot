# `packages/agent-factory/src/pool`

Shares the machine's limited resources among factory agents: work folders, cores for test and gate runs, running apps.

Many agents work at the same time in independent processes, and without limits they would exhaust the machine's cores and memory. Work folders are kept and reused in two separate pools: pi-slots, with dependencies installed, for coders, and bare reading folders for the roles that only read work, so that those never wait for or take a coder's folder.

A launch first queues for a folder, in `pi-slots.ts` or `reading-folders.ts`, which share one lease mechanism built on the queue of `pool.ts`; `pi-slots-folder.ts` brings the folder to the wanted commit. For an agent run on a warm Pi (the coding agent program), `pi-slot-host.ts` hands the assignment over a local socket to the folder's background host process, which streams Pi's events back and records through `agent-usage.ts` what CPU, memory and processes the launch used. A reading role that needs installed packages borrows a pi-slot for one call (`borrowed-folder.ts`). A command an agent starts through `factory slot` or `factory borrow`, and every step of the factory's own gates (a repository's checks), books cores by its kind in `core-budget.ts`, waits in one order and then runs measured and limited to them; `core-sizes.ts` sizes a check or probe by what recent runs on the machine used, or by a default while there are too few of them. The agents' browsers never wait: those alive are counted and leave commands fewer cores, but always enough for one full test suite. All shared state is files and process locks under the factory home, so a process that dies loses its place by itself; what a dead holder left in a pi-slot is saved before the folder is reset, in a reading folder it is discarded.

## Boundaries

- Imports nothing from the agents, task or wave areas above it, except in the host process's entry point `pi-slot-host-runner.ts`: what saves a dead holder's work is passed in by whoever leases or borrows a pi-slot
- A child whose parent waits for it while holding a slot or cores must never queue: that could deadlock the factory

## Where to change

- Change how many agents may run at once on the machine: `packages/agent-factory/src/pool/pi-slots.ts`, `packages/agent-factory/src/pool/reading-folders.ts`
- Change how many cores a kind of command books, what browsers count, or which waiting command starts first in the core budget: `packages/agent-factory/src/pool/core-budget.ts`, `packages/agent-factory/src/pool/core-sizes.ts`
- Change the queue order or how waiting works for folders and merges: `packages/agent-factory/src/pool/pool.ts`
- Change how dependencies get into an agent's work folder, or how a reading role borrows one: `packages/agent-factory/src/pool/borrowed-folder.ts`, `packages/agent-factory/src/pool/pi-slots-folder.ts`
- Change the protocol between a launch and the warm Pi process: `packages/agent-factory/src/pool/pi-slot-host-runner.ts`, `packages/agent-factory/src/pool/pi-slot-host.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`app-claims.ts`](pool/app-claims.ts.md)                   | Lets an agent claim, use and release a running copy of the app it works on, from the repository's app pool. |
| [`pi-slot-host-runner.ts`](pool/pi-slot-host-runner.ts.md) | Background process that keeps one Pi agent program warm in a work folder and runs one agent assignment at a time in it. |
| [`pi-slot-host.ts`](pool/pi-slot-host.ts.md)               | Launches an agent in a work folder's warm Pi process and records the launch, its waits and provider troubles. |
| [`pi-slots-folder.ts`](pool/pi-slots-folder.ts.md)         | Creates, resets and removes the reusable git worktrees agents work in, with or without installed dependencies. |
| [`pi-slots.ts`](pool/pi-slots.ts.md)                       | Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict. |
| [`pool.ts`](pool/pool.ts.md)                               | The shared queue with numbered slots by which separate factory processes take turns on limited resources. |
| [`test-slots.ts`](pool/test-slots.ts.md)                   | Limits how many test and gate runs execute at once on the machine, across every repository the factory serves. |

## Entry points

- [`packages/agent-factory/src/pool/pi-slot-host-runner.ts`](pool/pi-slot-host-runner.ts.md) — Host process of one pi-slot: `bun pi-slot-host-runner.ts <slot dir> <host lock>`

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/pi/`](pi.md)

## Imported by

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEvent`](pool/pi-slot-host.ts.md#interface-PiEvent) | type | ×9 | ×23 | One object of pi's rpc stdout, unchanged. | `packages/agent-factory/src/pool/pi-slot-host.ts:40` |
| [`lookPiSlots`](pool/pi-slots.ts.md#interface-lookPiSlots) | function | ×9 | ×8 | The pool as it is, read without a lock. | `packages/agent-factory/src/pool/pi-slots.ts:305-316` |
| [`PiSlot`](pool/pi-slots.ts.md#interface-PiSlot) | interface | ×6 | ×8 |  | `packages/agent-factory/src/pool/pi-slots.ts:35-40` |
| [`SlotDependencies`](pool/pi-slots-folder.ts.md#interface-SlotDependencies) | type | ×3 | ×7 | The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name). | `packages/agent-factory/src/pool/pi-slots-folder.ts:30` |
| [`SlotOwner`](pool/pi-slots.ts.md#interface-SlotOwner) | interface | ×3 | ×3 |  | `packages/agent-factory/src/pool/pi-slots.ts:42-45` |
| [`acquireSlot`](pool/pi-slots.ts.md#interface-acquireSlot) | function | ×3 | ×3 | A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when… | `packages/agent-factory/src/pool/pi-slots.ts:128-144` |
| [`isAssistantEnd`](pool/pi-slot-host.ts.md#interface-isAssistantEnd) | constant | ×3 | ×3 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:361` |
| [`refreshSlotPackages`](pool/pi-slots-folder.ts.md#interface-refreshSlotPackages) | function | ×3 | ×5 | Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the… | `packages/agent-factory/src/pool/pi-slots-folder.ts:64-71` |
| [`AgentRun`](pool/pi-slot-host.ts.md#interface-AgentRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:52-60` |
| [`Assignment`](pool/pi-slot-host.ts.md#interface-Assignment) | interface | ×2 | ×4 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:28-37` |
| [`SlotWait`](pool/pi-slot-host.ts.md#interface-SlotWait) | interface | ×2 | ×2 | When a launch asked for its pi-slot and when it got it, ISO. | `packages/agent-factory/src/pool/pi-slot-host.ts:322-325` |
| [`recordLaunch`](pool/pi-slot-host.ts.md#interface-recordLaunch) | function | ×2 | ×2 | Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the… | `packages/agent-factory/src/pool/pi-slot-host.ts:367-401` |
| [`slotWaitingFor`](pool/test-slots.ts.md#interface-slotWaitingFor) | function | ×2 | ×2 | Which queue one of `pids` waits for now, null when none. | `packages/agent-factory/src/pool/test-slots.ts:92-95` |
| [`startAgent`](pool/pi-slot-host.ts.md#interface-startAgent) | function | ×2 | ×2 | Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed. | `packages/agent-factory/src/pool/pi-slot-host.ts:138-148` |
| [`AGENT_BROWSER`](pool/app-claims.ts.md#interface-AGENT_BROWSER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/app-claims.ts:25` |
| [`LaunchRecord`](pool/pi-slot-host.ts.md#interface-LaunchRecord) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/pi-slot-host.ts:328-331` |
| [`RATE_LIMIT_PATTERN`](pool/pi-slot-host.ts.md#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:335` |
| [`RunEnd`](pool/pi-slot-host.ts.md#interface-RunEnd) | interface | ×1 | ×5 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:42-45` |
| [`SaveDeadHolderWork`](pool/pi-slots.ts.md#interface-SaveDeadHolderWork) | type | ×1 | ×1 | Saves what `deadHolder`, which died holding `slot` without `release`, left in its folder; throws to keep the folder. | `packages/agent-factory/src/pool/pi-slots.ts:54` |
| [`SlotCheckout`](pool/pi-slots-folder.ts.md#interface-SlotCheckout) | type | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:28` |
| [`SlotLease`](pool/pi-slots.ts.md#interface-SlotLease) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots.ts:47-51` |
| [`appLines`](pool/app-claims.ts.md#interface-appLines) | function | ×1 | ×2 |  | `packages/agent-factory/src/pool/app-claims.ts:55-57` |
| [`appSlotsOf`](pool/app-claims.ts.md#interface-appSlotsOf) | function | ×1 | ×3 | The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse. | `packages/agent-factory/src/pool/app-claims.ts:50-53` |
| [`closeBrowser`](pool/app-claims.ts.md#interface-closeBrowser) | function | ×1 | ×1 | Closes the browser of `session`; agent-browser exits 0 also when none runs. | `packages/agent-factory/src/pool/app-claims.ts:125-128` |
| [`piSlotCap`](pool/pi-slots.ts.md#interface-piSlotCap) | function | ×1 | ×1 | The machine-wide number of pi-slot folders: `FACTORY_PI_SLOTS` when a positive integer, else by memory. | `packages/agent-factory/src/pool/pi-slots.ts:82-84` |
| [`pinSlot`](pool/pi-slots.ts.md#interface-pinSlot) | function | ×1 | ×1 | Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the… | `packages/agent-factory/src/pool/pi-slots.ts:147-163` |
| [`pool`](pool/pool.ts.md#interface-pool) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pool.ts:83-152` |
| [`releaseApps`](pool/app-claims.ts.md#interface-releaseApps) | function | ×1 | ×1 | Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a… | `packages/agent-factory/src/pool/app-claims.ts:111-122` |
| [`runInSlot`](pool/test-slots.ts.md#interface-runInSlot) | function | ×1 | ×1 | `factory slot -- &lt;command...>`: runs `argv` holding a slot (directly with `FACTORY_SLOT_HELD` set); its exit code. | `packages/agent-factory/src/pool/test-slots.ts:98-122` |
| [`serveApp`](pool/app-claims.ts.md#interface-serveApp) | function | ×1 | ×1 | Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time. | `packages/agent-factory/src/pool/app-claims.ts:82-97` |
| [`slotPool`](pool/test-slots.ts.md#interface-slotPool) | function | ×1 | ×2 | The queue `name` as this process's environment configures it. | `packages/agent-factory/src/pool/test-slots.ts:49-56` |
| [`unpinSlot`](pool/pi-slots.ts.md#interface-unpinSlot) | function | ×1 | ×2 | Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap);… | `packages/agent-factory/src/pool/pi-slots.ts:172-175` |
| [`visitedApp`](pool/app-claims.ts.md#interface-visitedApp) | function | ×1 | ×1 | The app `folder` has for its browser, null without one. Refused once the pool took it back. | `packages/agent-factory/src/pool/app-claims.ts:100-108` |
| [`withSlot`](pool/test-slots.ts.md#interface-withSlot) | function | ×1 | ×1 | Runs `run` holding a slot, with the pool's `env` for its command; a wait that `stop()` ends answers as a killed command. | `packages/agent-factory/src/pool/test-slots.ts:73-82` |

**`PiEvent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:40` · type · ×9 files · ×23 uses

```ts
export type PiEvent
```

One object of pi's rpc stdout, unchanged.

**`lookPiSlots`** · `packages/agent-factory/src/pool/pi-slots.ts:305-316` · function · ×9 files · ×8 uses

```ts
export async function lookPiSlots(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock.

**`PiSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:35-40` · interface · ×6 files · ×8 uses

```ts
export interface PiSlot
```

**`SlotDependencies`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:30` · type · ×3 files · ×7 uses

```ts
export type SlotDependencies
```

The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name).

**`SlotOwner`** · `packages/agent-factory/src/pool/pi-slots.ts:42-45` · interface · ×3 files · ×3 uses

```ts
export interface SlotOwner
```

**`acquireSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:128-144` · function · ×3 files · ×3 uses

```ts
export async function acquireSlot(input: {
  repo: string;
  checkout: SlotCheckout;
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  prefer?: string;
  child?: boolean;
  stop: () => boolean;
  saveDeadHolderWork: SaveDeadHolderWork;
}): Promise<SlotLease | null>
```

A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when
`stop()` turned true while queued. A `child` never queues, so it never gets null. `prefer`: the folder of the slot
to take while free. `saveDeadHolderWork` runs on every slot whose holder died, also on one evicted for this lease.
`dependencies`: the links the folder's `.deps/` holds (absent: none).

**`isAssistantEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:361` · constant · ×3 files · ×3 uses

```ts
export const isAssistantEnd
```

**`refreshSlotPackages`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:64-71` · function · ×3 files · ×5 uses

```ts
export async function refreshSlotPackages(dir: string): Promise<string[]>
```

Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the package directories reinstalled (relative, "." the root).

**`AgentRun`** · `packages/agent-factory/src/pool/pi-slot-host.ts:52-60` · interface · ×2 files · ×3 uses

```ts
export interface AgentRun
```

**`Assignment`** · `packages/agent-factory/src/pool/pi-slot-host.ts:28-37` · interface · ×2 files · ×4 uses

```ts
export interface Assignment
```

**`SlotWait`** · `packages/agent-factory/src/pool/pi-slot-host.ts:322-325` · interface · ×2 files · ×2 uses

```ts
export interface SlotWait
```

When a launch asked for its pi-slot and when it got it, ISO.

**`recordLaunch`** · `packages/agent-factory/src/pool/pi-slot-host.ts:367-401` · function · ×2 files · ×2 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the
answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

**`slotWaitingFor`** · `packages/agent-factory/src/pool/test-slots.ts:92-95` · function · ×2 files · ×2 uses

```ts
export async function slotWaitingFor(pids: readonly number[]): Promise<SlotName | null>
```

Which queue one of `pids` waits for now, null when none.

**`startAgent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:138-148` · function · ×2 files · ×2 uses

```ts
export async function startAgent(lease: HostLease, assignment: Assignment): Promise<AgentRun>
```

Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed.

**`AGENT_BROWSER`** · `packages/agent-factory/src/pool/app-claims.ts:25` · constant · ×1 files · ×1 uses

```ts
export const AGENT_BROWSER
```

**`LaunchRecord`** · `packages/agent-factory/src/pool/pi-slot-host.ts:328-331` · interface · ×1 files · ×2 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/pool/pi-slot-host.ts:335` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```

**`RunEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:42-45` · interface · ×1 files · ×5 uses

```ts
export interface RunEnd
```

**`SaveDeadHolderWork`** · `packages/agent-factory/src/pool/pi-slots.ts:54` · type · ×1 files · ×1 uses

```ts
export type SaveDeadHolderWork
```

Saves what `deadHolder`, which died holding `slot` without `release`, left in its folder; throws to keep the folder.

**`SlotCheckout`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:28` · type · ×1 files · ×1 uses

```ts
export type SlotCheckout
```

**`SlotLease`** · `packages/agent-factory/src/pool/pi-slots.ts:47-51` · interface · ×1 files · ×1 uses

```ts
export interface SlotLease
```

**`appLines`** · `packages/agent-factory/src/pool/app-claims.ts:55-57` · function · ×1 files · ×2 uses

```ts
export function appLines(slots: AppSlots | undefined): string[]
```

**`appSlotsOf`** · `packages/agent-factory/src/pool/app-claims.ts:50-53` · function · ×1 files · ×3 uses

```ts
export function appSlotsOf(folder: string): AppSlots | undefined
```

The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse.

**`closeBrowser`** · `packages/agent-factory/src/pool/app-claims.ts:125-128` · function · ×1 files · ×1 uses

```ts
export async function closeBrowser(exec: Exec, session: string): Promise<void>
```

Closes the browser of `session`; agent-browser exits 0 also when none runs.

**`piSlotCap`** · `packages/agent-factory/src/pool/pi-slots.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function piSlotCap(env: Record<string, string | undefined>, memoryBytes: number): number
```

The machine-wide number of pi-slot folders: `FACTORY_PI_SLOTS` when a positive integer, else by memory.

**`pinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:147-163` · function · ×1 files · ×1 uses

```ts
export async function pinSlot(input: {
  repo: string;
  checkout: SlotCheckout;
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  saveDeadHolderWork: SaveDeadHolderWork;
}): Promise<PiSlot | null>
```

Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the cap (never queues, never above the cap).

**`pool`** · `packages/agent-factory/src/pool/pool.ts:83-152` · function · ×1 files · ×1 uses

```ts
export function pool<Owner>({ dir, size, pollMs }: { dir: string; size: number; pollMs: number }): Pool<Owner>
```

**`releaseApps`** · `packages/agent-factory/src/pool/app-claims.ts:111-122` · function · ×1 files · ×1 uses

```ts
export async function releaseApps(exec: Exec, folder: string): Promise<boolean>
```

Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a failure the folder has nothing either: the pool takes the app back by itself.

**`runInSlot`** · `packages/agent-factory/src/pool/test-slots.ts:98-122` · function · ×1 files · ×1 uses

```ts
export async function runInSlot(argv: string[], slots: SlotPool = slotPool()): Promise<number>
```

`factory slot -- <command...>`: runs `argv` holding a slot (directly with `FACTORY_SLOT_HELD` set); its exit code.

**`serveApp`** · `packages/agent-factory/src/pool/app-claims.ts:82-97` · function · ×1 files · ×1 uses

```ts
export async function serveApp(exec: Exec, folder: string, action: "claim" | "refresh", app: string): Promise<Served>
```

Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time.

**`slotPool`** · `packages/agent-factory/src/pool/test-slots.ts:49-56` · function · ×1 files · ×2 uses

```ts
export function slotPool(name: SlotName = "test", env: Env = process.env): SlotPool
```

The queue `name` as this process's environment configures it.

**`unpinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:172-175` · function · ×1 files · ×2 uses

```ts
export async function unpinSlot(owner: SlotOwner): Promise<void>
```

Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap); nothing when none is pinned.

**`visitedApp`** · `packages/agent-factory/src/pool/app-claims.ts:100-108` · function · ×1 files · ×1 uses

```ts
export async function visitedApp(exec: Exec, folder: string): Promise<AppClaim | null>
```

The app `folder` has for its browser, null without one. Refused once the pool took it back.

**`withSlot`** · `packages/agent-factory/src/pool/test-slots.ts:73-82` · function · ×1 files · ×1 uses

```ts
export async function withSlot(slots: SlotPool, stop: () => boolean, run: (env: Record<string, string>) => Promise<CommandResult>): Promise<CommandResult>
```

Runs `run` holding a slot, with the pool's `env` for its command; a wait that `stop()` ends answers as a killed command.
