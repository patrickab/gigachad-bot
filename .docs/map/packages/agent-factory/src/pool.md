# `packages/agent-factory/src/pool`

Shares the machine's limited resources among factory agents: work folders, cores for test and gate runs, running apps.

Many agents work at the same time in independent processes, and without limits they would exhaust the machine's cores and memory. Work folders are kept and reused in two separate pools: pi-slots, with dependencies installed, for coders, for the checks of a wave (a batch of tasks merged together) and for workspaces (long-lived folders of agents outside the factory), and bare reading folders for the roles that only read work, so that those never wait for a coder's folder and take one only to borrow it.

A launch first queues for a folder, or takes one at once when its parent waits for it, in `pi-slots.ts` or `reading-folders.ts`, which share one lease mechanism built on the queue of `pool.ts`; `pi-slots-folder.ts` brings the folder to the wanted commit. For an agent run on a warm Pi (the coding agent program), `pi-slot-host.ts` hands the assignment over a local socket to the folder's background host process, which streams Pi's events back. What CPU, memory and processes a launch used is recorded through `agent-usage.ts`: by the host process for a Pi agent, and for an agent on an engine thread by the process that runs it, from the engine's figures of the thread. A reading role that needs installed packages borrows a pi-slot for one call (`borrowed-folder.ts`). A command an agent starts through `factory slot` or `factory borrow`, and every step of the factory's own gates (a repository's checks), books cores by its kind in `core-budget.ts`, waits in one order and then runs measured and limited to them, where systemd can give it a group of its own; elsewhere it runs unlimited and unmeasured. A command inside a booked one books nothing and runs at once. `core-sizes.ts` sizes a check or probe by what recent runs on the machine used, or by a default while there are too few of them. The agents' browsers book nothing and take no cores from commands. Shared state is files and process locks, under the factory home but for the merge queues, which lie in the repository's git directory, so a process that dies loses its place by itself; a pi-slot pinned to a workspace stays held without a process. What a dead task left in a pi-slot is committed to its branch before the folder is reset, or kept under a ref of the repository when the checkout is not ready for a commit or the task has no entry; when the commit or the keeping fails, the folder and the work stay and the launch that wanted the folder fails. What a dead holder left in a reading folder is discarded.

## Boundaries

- Imports nothing from the agents, task or wave areas above it, except in the host process's entry point `pi-slot-host-runner.ts`: what saves a dead holder's work is passed in by whoever leases or borrows a pi-slot
- A child whose parent waits for it while holding a slot or cores must never queue for more of the same: that could deadlock the factory

## Where to change

- Change how many agents may run at once on the machine: `packages/agent-factory/src/pool/pi-slots.ts`, `packages/agent-factory/src/pool/reading-folders.ts`
- Change how many cores a kind of command books, or which waiting command starts first in the core budget: `packages/agent-factory/src/pool/core-budget.ts`, `packages/agent-factory/src/pool/core-sizes.ts`
- Change the queue order or how waiting works for folders and merges: `packages/agent-factory/src/pool/pool.ts`
- Change how dependencies get into an agent's work folder, or how a reading role borrows one: `packages/agent-factory/src/pool/borrowed-folder.ts`, `packages/agent-factory/src/pool/pi-slots-folder.ts`
- Change the protocol between a launch and the warm Pi process: `packages/agent-factory/src/pool/pi-slot-host-runner.ts`, `packages/agent-factory/src/pool/pi-slot-host.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`agent-usage.ts`](pool/agent-usage.ts.md)                 | Measures how much CPU, memory and processes one agent launch uses, and marks the agent as running meanwhile. |
| [`app-claims.ts`](pool/app-claims.ts.md)                   | Lets an agent claim, use and release a running copy of the app it works on, from the repository's app pool. |
| [`borrowed-folder.ts`](pool/borrowed-folder.ts.md)         | Lends agents that only read a work folder with installed dependencies, for one command or one preview. |
| [`core-budget.ts`](pool/core-budget.ts.md)                 | Shares the machine's processor cores among heavy commands: each waits its turn, then runs on the cores it booked. |
| [`core-sizes.ts`](pool/core-sizes.ts.md)                   | Works out how many processor cores a check or test probe should reserve, from what its recent runs used. |
| [`pi-slot-host-runner.ts`](pool/pi-slot-host-runner.ts.md) | Background process that keeps one Pi agent program warm in a work folder and runs one agent assignment at a time in it. |
| [`pi-slot-host.ts`](pool/pi-slot-host.ts.md)               | Launches an agent in a work folder's warm Pi process and records the launch, its waits and provider troubles. |
| [`pi-slots-folder.ts`](pool/pi-slots-folder.ts.md)         | Creates, resets and removes the reusable git worktrees agents work in, with or without installed dependencies. |
| [`pi-slots.ts`](pool/pi-slots.ts.md)                       | Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict. |
| [`pool.ts`](pool/pool.ts.md)                               | The shared queue with numbered slots by which separate factory processes take turns on limited resources. |
| [`reading-folders.ts`](pool/reading-folders.ts.md)         | Hands out bare work folders to agents that only read code, apart from the folders coders work in. |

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
- [`packages/agent-factory/src/central/`](central.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lookPiSlots`](pool/pi-slots.ts.md#interface-lookPiSlots) | function | ×10 | ×9 | The pool as it is, read without a lock. | `packages/agent-factory/src/pool/pi-slots.ts:366-368` |
| [`PiEvent`](pool/pi-slot-host.ts.md#interface-PiEvent) | type | ×9 | ×29 | One object of pi's rpc stdout, unchanged. | `packages/agent-factory/src/pool/pi-slot-host.ts:41` |
| [`PiSlot`](pool/pi-slots.ts.md#interface-PiSlot) | interface | ×6 | ×8 |  | `packages/agent-factory/src/pool/pi-slots.ts:43-48` |
| [`SlotOwner`](pool/pi-slots.ts.md#interface-SlotOwner) | interface | ×6 | ×7 |  | `packages/agent-factory/src/pool/pi-slots.ts:50-53` |
| [`SlotDependencies`](pool/pi-slots-folder.ts.md#interface-SlotDependencies) | type | ×4 | ×7 | The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name). | `packages/agent-factory/src/pool/pi-slots-folder.ts:34` |
| [`isAssistantEnd`](pool/pi-slot-host.ts.md#interface-isAssistantEnd) | constant | ×3 | ×4 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:365` |
| [`lookReadingFolders`](pool/reading-folders.ts.md#interface-lookReadingFolders) | function | ×3 | ×3 | The pool as it is, read without a lock: the shape of `lookPiSlots`. | `packages/agent-factory/src/pool/reading-folders.ts:53-55` |
| [`refreshSlotPackages`](pool/pi-slots-folder.ts.md#interface-refreshSlotPackages) | function | ×3 | ×5 | Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the… | `packages/agent-factory/src/pool/pi-slots-folder.ts:89-93` |
| [`withBorrowedFolder`](pool/borrowed-folder.ts.md#interface-withBorrowedFolder) | function | ×3 | ×3 | Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only. | `packages/agent-factory/src/pool/borrowed-folder.ts:19-31` |
| [`AgentRun`](pool/pi-slot-host.ts.md#interface-AgentRun) | interface | ×2 | ×3 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:53-61` |
| [`Assignment`](pool/pi-slot-host.ts.md#interface-Assignment) | interface | ×2 | ×4 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:29-38` |
| [`CoreRequest`](pool/core-budget.ts.md#interface-CoreRequest) | type | ×2 | ×2 | A browser is never booked. | `packages/agent-factory/src/pool/core-budget.ts:43` |
| [`SlotWait`](pool/pi-slot-host.ts.md#interface-SlotWait) | interface | ×2 | ×3 | When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role. | `packages/agent-factory/src/pool/pi-slot-host.ts:325-329` |
| [`acquireSlot`](pool/pi-slots.ts.md#interface-acquireSlot) | function | ×2 | ×2 | A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when… | `packages/agent-factory/src/pool/pi-slots.ts:166-168` |
| [`isWaitingForCores`](pool/core-budget.ts.md#interface-isWaitingForCores) | function | ×2 | ×2 | Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now. | `packages/agent-factory/src/pool/core-budget.ts:329-333` |
| [`measureThreadAgent`](pool/agent-usage.ts.md#interface-measureThreadAgent) | function | ×2 | ×2 | Measures the launch of `session` as a thread of `engine`, from now on. | `packages/agent-factory/src/pool/agent-usage.ts:202-211` |
| [`pinnedSlot`](pool/pi-slots.ts.md#interface-pinnedSlot) | function | ×2 | ×2 | The slot pinned to `owner`; null when none. | `packages/agent-factory/src/pool/pi-slots.ts:200-203` |
| [`recordLaunch`](pool/pi-slot-host.ts.md#interface-recordLaunch) | function | ×2 | ×2 | Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the… | `packages/agent-factory/src/pool/pi-slot-host.ts:371-406` |
| [`startAgent`](pool/pi-slot-host.ts.md#interface-startAgent) | function | ×2 | ×2 | Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed. | `packages/agent-factory/src/pool/pi-slot-host.ts:139-151` |
| [`AGENT_BROWSER`](pool/app-claims.ts.md#interface-AGENT_BROWSER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/app-claims.ts:25` |
| [`LaunchRecord`](pool/pi-slot-host.ts.md#interface-LaunchRecord) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/pi-slot-host.ts:332-335` |
| [`RATE_LIMIT_PATTERN`](pool/pi-slot-host.ts.md#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:339` |
| [`RunEnd`](pool/pi-slot-host.ts.md#interface-RunEnd) | interface | ×1 | ×5 |  | `packages/agent-factory/src/pool/pi-slot-host.ts:43-46` |
| [`SlotLease`](pool/pi-slots.ts.md#interface-SlotLease) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots.ts:55-64` |
| [`ThreadMeasurement`](pool/agent-usage.ts.md#interface-ThreadMeasurement) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/agent-usage.ts:30-33` |
| [`acquireReadingFolder`](pool/reading-folders.ts.md#interface-acquireReadingFolder) | function | ×1 | ×1 | A lease on a reading folder of `repo` whose files are exactly `commit`; null when `stop()` turned true while queued. A… | `packages/agent-factory/src/pool/reading-folders.ts:39-50` |
| [`appLines`](pool/app-claims.ts.md#interface-appLines) | function | ×1 | ×2 |  | `packages/agent-factory/src/pool/app-claims.ts:55-57` |
| [`appSlotsOf`](pool/app-claims.ts.md#interface-appSlotsOf) | function | ×1 | ×3 | The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse. | `packages/agent-factory/src/pool/app-claims.ts:50-53` |
| [`closeBrowser`](pool/app-claims.ts.md#interface-closeBrowser) | function | ×1 | ×1 | Closes the browser of `session`; agent-browser exits 0 also when none runs. | `packages/agent-factory/src/pool/app-claims.ts:125-128` |
| [`isRegisteredWorktree`](pool/pi-slots-folder.ts.md#interface-isRegisteredWorktree) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:142-147` |
| [`pinSlot`](pool/pi-slots.ts.md#interface-pinSlot) | function | ×1 | ×1 | Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the… | `packages/agent-factory/src/pool/pi-slots.ts:181-197` |
| [`pool`](pool/pool.ts.md#interface-pool) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pool.ts:83-152` |
| [`releaseApps`](pool/app-claims.ts.md#interface-releaseApps) | function | ×1 | ×1 | Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a… | `packages/agent-factory/src/pool/app-claims.ts:111-122` |
| [`runBooked`](pool/core-budget.ts.md#interface-runBooked) | function | ×1 | ×1 | Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command. | `packages/agent-factory/src/pool/core-budget.ts:252-274` |
| [`runBookedAttached`](pool/core-budget.ts.md#interface-runBookedAttached) | function | ×1 | ×1 | `runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's… | `packages/agent-factory/src/pool/core-budget.ts:280-314` |
| [`runInBorrowedFolder`](pool/borrowed-folder.ts.md#interface-runInBorrowedFolder) | function | ×1 | ×1 | Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative… | `packages/agent-factory/src/pool/borrowed-folder.ts:34-46` |
| [`serveApp`](pool/app-claims.ts.md#interface-serveApp) | function | ×1 | ×1 | Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time. | `packages/agent-factory/src/pool/app-claims.ts:82-97` |
| [`unpinSlot`](pool/pi-slots.ts.md#interface-unpinSlot) | function | ×1 | ×1 | Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap);… | `packages/agent-factory/src/pool/pi-slots.ts:206-209` |
| [`visitedApp`](pool/app-claims.ts.md#interface-visitedApp) | function | ×1 | ×1 | The app `folder` has for its browser, null without one. Refused once the pool took it back. | `packages/agent-factory/src/pool/app-claims.ts:100-108` |

**`lookPiSlots`** · `packages/agent-factory/src/pool/pi-slots.ts:366-368` · function · ×10 files · ×9 uses

```ts
export async function lookPiSlots(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock.

**`PiEvent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:41` · type · ×9 files · ×29 uses

```ts
export type PiEvent
```

One object of pi's rpc stdout, unchanged.

**`PiSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:43-48` · interface · ×6 files · ×8 uses

```ts
export interface PiSlot
```

**`SlotOwner`** · `packages/agent-factory/src/pool/pi-slots.ts:50-53` · interface · ×6 files · ×7 uses

```ts
export interface SlotOwner
```

**`SlotDependencies`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:34` · type · ×4 files · ×7 uses

```ts
export type SlotDependencies
```

The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name).

**`isAssistantEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:365` · constant · ×3 files · ×4 uses

```ts
export const isAssistantEnd
```

**`lookReadingFolders`** · `packages/agent-factory/src/pool/reading-folders.ts:53-55` · function · ×3 files · ×3 uses

```ts
export async function lookReadingFolders(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock: the shape of `lookPiSlots`.

**`refreshSlotPackages`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:89-93` · function · ×3 files · ×5 uses

```ts
export async function refreshSlotPackages(dir: string): Promise<string[]>
```

Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the package directories reinstalled (relative, "." the root).

**`withBorrowedFolder`** · `packages/agent-factory/src/pool/borrowed-folder.ts:19-31` · function · ×3 files · ×3 uses

```ts
export async function withBorrowedFolder<T>(
  input: { repo: string; commit: string; dependencies?: SlotDependencies; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
  run: (folder: string) => Promise<T>,
): Promise<T>
```

Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only.

**`AgentRun`** · `packages/agent-factory/src/pool/pi-slot-host.ts:53-61` · interface · ×2 files · ×3 uses

```ts
export interface AgentRun
```

**`Assignment`** · `packages/agent-factory/src/pool/pi-slot-host.ts:29-38` · interface · ×2 files · ×4 uses

```ts
export interface Assignment
```

**`CoreRequest`** · `packages/agent-factory/src/pool/core-budget.ts:43` · type · ×2 files · ×2 uses

```ts
export type CoreRequest
```

A browser is never booked.

**`SlotWait`** · `packages/agent-factory/src/pool/pi-slot-host.ts:325-329` · interface · ×2 files · ×3 uses

```ts
export interface SlotWait
```

When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role.

**`acquireSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:166-168` · function · ×2 files · ×2 uses

```ts
export async function acquireSlot(input: FolderRequest): Promise<SlotLease | null>
```

A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when
`stop()` turned true while queued. A `child` never queues, so it never gets null. `prefer`: the folder of the slot
to take while free. `saveDeadHolderWork` runs on every slot whose holder died, also on one evicted for this lease.
`dependencies`: the links the folder's `.deps/` holds (absent: none).

**`isWaitingForCores`** · `packages/agent-factory/src/pool/core-budget.ts:329-333` · function · ×2 files · ×2 uses

```ts
export async function isWaitingForCores(pids: readonly number[]): Promise<boolean>
```

Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now.

**`measureThreadAgent`** · `packages/agent-factory/src/pool/agent-usage.ts:202-211` · function · ×2 files · ×2 uses

```ts
export function measureThreadAgent(session: string, engine: Pick<Engine, "resourceUsage">): ThreadMeasurement
```

Measures the launch of `session` as a thread of `engine`, from now on.

**`pinnedSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:200-203` · function · ×2 files · ×2 uses

```ts
export async function pinnedSlot(owner: SlotOwner): Promise<PiSlot | null>
```

The slot pinned to `owner`; null when none.

**`recordLaunch`** · `packages/agent-factory/src/pool/pi-slot-host.ts:371-406` · function · ×2 files · ×2 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before `startAgent`) and the slot wait before it; the
answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

**`startAgent`** · `packages/agent-factory/src/pool/pi-slot-host.ts:139-151` · function · ×2 files · ×2 uses

```ts
export async function startAgent(lease: HostLease, assignment: Assignment): Promise<AgentRun>
```

Runs `assignment` in the slot's warm pi, starting or replacing its host first when needed.

**`AGENT_BROWSER`** · `packages/agent-factory/src/pool/app-claims.ts:25` · constant · ×1 files · ×1 uses

```ts
export const AGENT_BROWSER
```

**`LaunchRecord`** · `packages/agent-factory/src/pool/pi-slot-host.ts:332-335` · interface · ×1 files · ×2 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/pool/pi-slot-host.ts:339` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```

**`RunEnd`** · `packages/agent-factory/src/pool/pi-slot-host.ts:43-46` · interface · ×1 files · ×5 uses

```ts
export interface RunEnd
```

**`SlotLease`** · `packages/agent-factory/src/pool/pi-slots.ts:55-64` · interface · ×1 files · ×1 uses

```ts
export interface SlotLease
```

**`ThreadMeasurement`** · `packages/agent-factory/src/pool/agent-usage.ts:30-33` · interface · ×1 files · ×1 uses

```ts
export interface ThreadMeasurement extends AgentMeasurement
```

**`acquireReadingFolder`** · `packages/agent-factory/src/pool/reading-folders.ts:39-50` · function · ×1 files · ×1 uses

```ts
export async function acquireReadingFolder(input: {
  repo: string;
  commit: string;
  dependencies?: SlotDependencies;
  owner: SlotOwner;
  prefer?: string;
  child?: boolean;
  stop: () => boolean;
}): Promise<SlotLease | null>
```

A lease on a reading folder of `repo` whose files are exactly `commit`; null when `stop()` turned true while queued.
A `child` never queues, so it never gets null. `prefer`: the folder to take while free.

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

**`isRegisteredWorktree`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:142-147` · function · ×1 files · ×1 uses

```ts
export async function isRegisteredWorktree(repo: string, dir: string): Promise<boolean>
```

**`pinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:181-197` · function · ×1 files · ×1 uses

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

**`runBooked`** · `packages/agent-factory/src/pool/core-budget.ts:252-274` · function · ×1 files · ×1 uses

```ts
export async function runBooked(argv: string[], request: CoreRequest, options: BookedOptions): Promise<MeasuredResult>
```

Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command.

**`runBookedAttached`** · `packages/agent-factory/src/pool/core-budget.ts:280-314` · function · ×1 files · ×1 uses

```ts
export async function runBookedAttached(argv: string[], request: CoreRequest, folder?: string): Promise<number>
```

`runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's exit code, 128 + the signal that ended it.
When the booked cores were not enforced, a line on stderr says so once the command ended: only then it is known.

**`runInBorrowedFolder`** · `packages/agent-factory/src/pool/borrowed-folder.ts:34-46` · function · ×1 files · ×1 uses

```ts
export async function runInBorrowedFolder(
  argv: string[],
  { cwd, owner, saveDeadHolderWork }: { cwd: string; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
): Promise<number>
```

Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative directory and with the same `.deps` links; its exit code.

**`serveApp`** · `packages/agent-factory/src/pool/app-claims.ts:82-97` · function · ×1 files · ×1 uses

```ts
export async function serveApp(exec: Exec, folder: string, action: "claim" | "refresh", app: string): Promise<Served>
```

Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time.

**`unpinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:206-209` · function · ×1 files · ×1 uses

```ts
export async function unpinSlot(owner: SlotOwner): Promise<void>
```

Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap); nothing when none is pinned.

**`visitedApp`** · `packages/agent-factory/src/pool/app-claims.ts:100-108` · function · ×1 files · ×1 uses

```ts
export async function visitedApp(exec: Exec, folder: string): Promise<AppClaim | null>
```

The app `folder` has for its browser, null without one. Refused once the pool took it back.
