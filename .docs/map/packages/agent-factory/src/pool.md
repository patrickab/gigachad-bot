# `packages/agent-factory/src/pool`

Shares the machine's limited resources among factory agents: work folders, cores for test and gate runs, running apps.

Many agents work at the same time in independent processes, and without limits they would exhaust the machine's cores and memory. Work folders are kept and reused in two separate pools: pi-slots, with dependencies installed, for coders, for the checks of a wave (a batch of tasks merged together) and for workspaces (long-lived folders of agents outside the factory), and bare reading folders for the roles that only read work, so that those never wait for a coder's folder and take one only to borrow it.

A launch first queues for a folder, or takes one at once when its parent waits for it, in `pi-slots.ts` or `reading-folders.ts`, which share one lease mechanism built on the queue of `memory-store/slot-pool`; `pi-slots-folder.ts` brings the folder to the wanted commit. `launch-record.ts` holds what one launch is made of and records its run facts. What CPU, memory and processes a launch used is recorded through `agent-usage.ts`, by the process that runs the agent, from the engine's figures of its thread. A reading role that needs installed packages borrows a pi-slot for one call (`borrowed-folder.ts`). A command an agent starts through `factory slot` or `factory borrow`, and every step of the factory's own gates (a repository's checks), books cores by its kind in `core-budget.ts`, waits in one order and then runs measured and limited to them, where systemd can give it a group of its own; elsewhere it runs unlimited and unmeasured. A command inside a booked one books nothing and runs at once. `core-sizes.ts` sizes a check or probe by what recent runs on the machine used, or by a default while there are too few of them. `test-streaks.ts` derives from the recorded command facts which tests a task keeps running slowly without a pass. The agents' browsers book nothing and take no cores from commands. Shared state is files and process locks, under the factory home, so a process that dies loses its place by itself; a pi-slot pinned to a workspace stays held without a process. What a dead task left in a pi-slot is committed to its branch before the folder is reset, or kept under a ref of the repository when the checkout is not ready for a commit or the task has no entry; when the commit or the keeping fails, the folder and the work stay and the launch that wanted the folder fails. What a dead holder left in a reading folder is discarded.

## Boundaries

- Imports nothing from the agents, task or wave areas above it: what saves a dead holder's work is passed in by whoever leases or borrows a pi-slot
- A child whose parent waits for it while holding a slot or cores must never queue for more of the same: that could deadlock the factory

## Where to change

- Change how many agents may run at once on the machine: `packages/agent-factory/src/pool/pi-slots.ts`, `packages/agent-factory/src/pool/reading-folders.ts`
- Change how many cores a kind of command books, or which waiting command starts first in the core budget: `packages/agent-factory/src/pool/core-budget.ts`, `packages/agent-factory/src/pool/core-sizes.ts`
- Change how dependencies get into an agent's work folder, or how a reading role borrows one: `packages/agent-factory/src/pool/borrowed-folder.ts`, `packages/agent-factory/src/pool/pi-slots-folder.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`agent-usage.ts`](pool/agent-usage.ts.md)         | Measures how much CPU, memory and processes one agent launch uses, and marks the agent as running meanwhile. |
| [`app-claims.ts`](pool/app-claims.ts.md)           | Lets an agent claim, use and release a running copy of the app it works on, from the repository's app pool. |
| [`borrowed-folder.ts`](pool/borrowed-folder.ts.md) | Lends agents that only read a work folder with installed dependencies, for one command or one preview. |
| [`core-budget.ts`](pool/core-budget.ts.md)         | Shares the machine's processor cores among heavy commands: each waits its turn, then runs on the cores it booked. |
| [`core-sizes.ts`](pool/core-sizes.ts.md)           | Works out how many processor cores a check or test probe should reserve, from what its recent runs used. |
| [`launch-record.ts`](pool/launch-record.ts.md)     | What one launch of an agent is made of and records. |
| [`pi-slots-folder.ts`](pool/pi-slots-folder.ts.md) | Creates, resets and removes the reusable git worktrees agents work in, with or without installed dependencies. |
| [`pi-slots.ts`](pool/pi-slots.ts.md)               | Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict. |
| [`reading-folders.ts`](pool/reading-folders.ts.md) | Hands out bare work folders to agents that only read code, apart from the folders coders work in. |
| [`test-streaks.ts`](pool/test-streaks.ts.md)       | Which tests a task is stuck on (contract test-runs): run again and again, slowly, without a pass. |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/base/`](base.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/central/`](central.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lookPiSlots`](pool/pi-slots.ts.md#interface-lookPiSlots) | function | ×8 | ×8 | The pool as it is, read without a lock. | `packages/agent-factory/src/pool/pi-slots.ts:358-360` |
| [`PiSlot`](pool/pi-slots.ts.md#interface-PiSlot) | interface | ×7 | ×9 |  | `packages/agent-factory/src/pool/pi-slots.ts:42-46` |
| [`SlotOwner`](pool/pi-slots.ts.md#interface-SlotOwner) | interface | ×7 | ×8 |  | `packages/agent-factory/src/pool/pi-slots.ts:48-51` |
| [`PiEvent`](pool/launch-record.ts.md#interface-PiEvent) | type | ×6 | ×21 |  | `packages/agent-factory/src/pool/launch-record.ts:24` |
| [`SlotDependencies`](pool/pi-slots-folder.ts.md#interface-SlotDependencies) | type | ×4 | ×7 | The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name). | `packages/agent-factory/src/pool/pi-slots-folder.ts:34` |
| [`StuckTest`](pool/test-streaks.ts.md#interface-StuckTest) | type | ×4 | ×6 | A test one task runs again and again without a pass. | `packages/agent-factory/src/pool/test-streaks.ts:12` |
| [`isAssistantEnd`](pool/launch-record.ts.md#interface-isAssistantEnd) | constant | ×4 | ×5 |  | `packages/agent-factory/src/pool/launch-record.ts:95` |
| [`refreshSlotPackages`](pool/pi-slots-folder.ts.md#interface-refreshSlotPackages) | function | ×3 | ×5 | Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the… | `packages/agent-factory/src/pool/pi-slots-folder.ts:89-93` |
| [`stuckTestKey`](pool/test-streaks.ts.md#interface-stuckTestKey) | function | ×3 | ×3 | The key of one report of a streak; the next report of the same streak has another. | `packages/agent-factory/src/pool/test-streaks.ts:41-44` |
| [`withBorrowedFolder`](pool/borrowed-folder.ts.md#interface-withBorrowedFolder) | function | ×3 | ×3 | Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only. | `packages/agent-factory/src/pool/borrowed-folder.ts:19-31` |
| [`Assignment`](pool/launch-record.ts.md#interface-Assignment) | interface | ×2 | ×3 |  | `packages/agent-factory/src/pool/launch-record.ts:13-22` |
| [`CoreRequest`](pool/core-budget.ts.md#interface-CoreRequest) | type | ×2 | ×2 | A browser is never booked. | `packages/agent-factory/src/pool/core-budget.ts:47` |
| [`SlotWait`](pool/launch-record.ts.md#interface-SlotWait) | interface | ×2 | ×3 | When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role. | `packages/agent-factory/src/pool/launch-record.ts:40-44` |
| [`acquireSlot`](pool/pi-slots.ts.md#interface-acquireSlot) | function | ×2 | ×2 | A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when… | `packages/agent-factory/src/pool/pi-slots.ts:164-166` |
| [`isWaitingForCores`](pool/core-budget.ts.md#interface-isWaitingForCores) | function | ×2 | ×2 | Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now. | `packages/agent-factory/src/pool/core-budget.ts:350-354` |
| [`lookReadingFolders`](pool/reading-folders.ts.md#interface-lookReadingFolders) | function | ×2 | ×2 | The pool as it is, read without a lock: the shape of `lookPiSlots`. | `packages/agent-factory/src/pool/reading-folders.ts:68-70` |
| [`measureThreadAgent`](pool/agent-usage.ts.md#interface-measureThreadAgent) | function | ×2 | ×2 | Measures the launch of `session` as a thread of `engine`, from now on. | `packages/agent-factory/src/pool/agent-usage.ts:125-154` |
| [`pinnedSlot`](pool/pi-slots.ts.md#interface-pinnedSlot) | function | ×2 | ×2 | The slot pinned to `owner`; null when none. | `packages/agent-factory/src/pool/pi-slots.ts:198-201` |
| [`recordLaunch`](pool/launch-record.ts.md#interface-recordLaunch) | function | ×2 | ×2 | Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;… | `packages/agent-factory/src/pool/launch-record.ts:101-136` |
| [`stuckTests`](pool/test-streaks.ts.md#interface-stuckTests) | function | ×2 | ×2 | The open streaks of `commands` (any tasks, any order) that reached a report, one per task and test. | `packages/agent-factory/src/pool/test-streaks.ts:17-38` |
| [`AGENT_BROWSER`](pool/app-claims.ts.md#interface-AGENT_BROWSER) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/app-claims.ts:25` |
| [`LaunchRecord`](pool/launch-record.ts.md#interface-LaunchRecord) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/launch-record.ts:47-50` |
| [`RATE_LIMIT_PATTERN`](pool/launch-record.ts.md#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/launch-record.ts:54` |
| [`RunEnd`](pool/launch-record.ts.md#interface-RunEnd) | interface | ×1 | ×3 |  | `packages/agent-factory/src/pool/launch-record.ts:26-29` |
| [`SlotLease`](pool/pi-slots.ts.md#interface-SlotLease) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots.ts:53-62` |
| [`ThreadMeasurement`](pool/agent-usage.ts.md#interface-ThreadMeasurement) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/agent-usage.ts:19-28` |
| [`acquireReadingFolder`](pool/reading-folders.ts.md#interface-acquireReadingFolder) | function | ×1 | ×1 | A lease on a reading folder of `repo` whose files are exactly `commit`; null when `stop()` turned true while queued. A… | `packages/agent-factory/src/pool/reading-folders.ts:54-65` |
| [`appLines`](pool/app-claims.ts.md#interface-appLines) | function | ×1 | ×2 |  | `packages/agent-factory/src/pool/app-claims.ts:55-57` |
| [`appSlotsOf`](pool/app-claims.ts.md#interface-appSlotsOf) | function | ×1 | ×3 | The apps `folder`'s `factory.yaml` declares; undefined without any. Throws on a file that does not parse. | `packages/agent-factory/src/pool/app-claims.ts:50-53` |
| [`closeBrowser`](pool/app-claims.ts.md#interface-closeBrowser) | function | ×1 | ×1 | Closes the browser of `session`; agent-browser exits 0 also when none runs. | `packages/agent-factory/src/pool/app-claims.ts:125-128` |
| [`isRegisteredWorktree`](pool/pi-slots-folder.ts.md#interface-isRegisteredWorktree) | function | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots-folder.ts:142-147` |
| [`pinSlot`](pool/pi-slots.ts.md#interface-pinSlot) | function | ×1 | ×1 | Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the… | `packages/agent-factory/src/pool/pi-slots.ts:179-195` |
| [`releaseApps`](pool/app-claims.ts.md#interface-releaseApps) | function | ×1 | ×1 | Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a… | `packages/agent-factory/src/pool/app-claims.ts:111-122` |
| [`runBooked`](pool/core-budget.ts.md#interface-runBooked) | function | ×1 | ×1 | Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command. | `packages/agent-factory/src/pool/core-budget.ts:256-278` |
| [`runBookedAttached`](pool/core-budget.ts.md#interface-runBookedAttached) | function | ×1 | ×1 | `runBooked` for a command line, on this process's own streams and in `folder` (absent: the caller's): the command's… | `packages/agent-factory/src/pool/core-budget.ts:284-322` |
| [`runInBorrowedFolder`](pool/borrowed-folder.ts.md#interface-runInBorrowedFolder) | function | ×1 | ×1 | Runs `argv` booked as a probe, in a folder borrowed at the HEAD commit of `cwd`'s worktree, in the same relative… | `packages/agent-factory/src/pool/borrowed-folder.ts:34-46` |
| [`serveApp`](pool/app-claims.ts.md#interface-serveApp) | function | ×1 | ×1 | Gives `folder` a warm `app` (or brings the one it has) to its current files. The folder keeps one app at a time. | `packages/agent-factory/src/pool/app-claims.ts:82-97` |
| [`unpinSlot`](pool/pi-slots.ts.md#interface-unpinSlot) | function | ×1 | ×1 | Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap);… | `packages/agent-factory/src/pool/pi-slots.ts:204-207` |
| [`visitedApp`](pool/app-claims.ts.md#interface-visitedApp) | function | ×1 | ×1 | The app `folder` has for its browser, null without one. Refused once the pool took it back. | `packages/agent-factory/src/pool/app-claims.ts:100-108` |

**`lookPiSlots`** · `packages/agent-factory/src/pool/pi-slots.ts:358-360` · function · ×8 files · ×8 uses

```ts
export async function lookPiSlots(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock.

**`PiSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:42-46` · interface · ×7 files · ×9 uses

```ts
export interface PiSlot
```

**`SlotOwner`** · `packages/agent-factory/src/pool/pi-slots.ts:48-51` · interface · ×7 files · ×8 uses

```ts
export interface SlotOwner
```

**`PiEvent`** · `packages/agent-factory/src/pool/launch-record.ts:24` · type · ×6 files · ×21 uses

```ts
export type PiEvent
```

**`SlotDependencies`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:34` · type · ×4 files · ×7 uses

```ts
export type SlotDependencies
```

The cross-repository dependencies a slot folder links, as shared checkouts of the plan `plan` (its name).

**`StuckTest`** · `packages/agent-factory/src/pool/test-streaks.ts:12` · type · ×4 files · ×6 uses

```ts
export type StuckTest
```

A test one task runs again and again without a pass.

**`isAssistantEnd`** · `packages/agent-factory/src/pool/launch-record.ts:95` · constant · ×4 files · ×5 uses

```ts
export const isAssistantEnd
```

**`refreshSlotPackages`** · `packages/agent-factory/src/pool/pi-slots-folder.ts:89-93` · function · ×3 files · ×5 uses

```ts
export async function refreshSlotPackages(dir: string): Promise<string[]>
```

Reinstalls the packages of the pi-slot folder `dir` whose lockfile differs from what its node_modules match; the package directories reinstalled (relative, "." the root).

**`stuckTestKey`** · `packages/agent-factory/src/pool/test-streaks.ts:41-44` · function · ×3 files · ×3 uses

```ts
export function stuckTestKey(stuck: StuckTest): string
```

The key of one report of a streak; the next report of the same streak has another.

**`withBorrowedFolder`** · `packages/agent-factory/src/pool/borrowed-folder.ts:19-31` · function · ×3 files · ×3 uses

```ts
export async function withBorrowedFolder<T>(
  input: { repo: string; commit: string; dependencies?: SlotDependencies; owner: SlotOwner; saveDeadHolderWork: SaveDeadHolderWork },
  run: (folder: string) => Promise<T>,
): Promise<T>
```

Runs `run` in a pi-slot folder of `repo` prepared at `commit`, leased as a child of `owner` for the call only.

**`Assignment`** · `packages/agent-factory/src/pool/launch-record.ts:13-22` · interface · ×2 files · ×3 uses

```ts
export interface Assignment
```

**`CoreRequest`** · `packages/agent-factory/src/pool/core-budget.ts:47` · type · ×2 files · ×2 uses

```ts
export type CoreRequest
```

A browser is never booked.

**`SlotWait`** · `packages/agent-factory/src/pool/launch-record.ts:40-44` · interface · ×2 files · ×3 uses

```ts
export interface SlotWait
```

When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role.

**`acquireSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:164-166` · function · ×2 files · ×2 uses

```ts
export async function acquireSlot(input: FolderRequest): Promise<SlotLease | null>
```

A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when
`stop()` turned true while queued. A `child` never queues, so it never gets null. `prefer`: the folder of the slot
to take while free. `saveDeadHolderWork` runs on every slot whose holder died, also on one evicted for this lease.
`dependencies`: the links the folder's `.deps/` holds (absent: none).

**`isWaitingForCores`** · `packages/agent-factory/src/pool/core-budget.ts:350-354` · function · ×2 files · ×2 uses

```ts
export async function isWaitingForCores(pids: readonly number[]): Promise<boolean>
```

Whether one of `pids`, or a child of one (a runner's Pi runs the per-turn gates), waits for cores now.

**`lookReadingFolders`** · `packages/agent-factory/src/pool/reading-folders.ts:68-70` · function · ×2 files · ×2 uses

```ts
export async function lookReadingFolders(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock: the shape of `lookPiSlots`.

**`measureThreadAgent`** · `packages/agent-factory/src/pool/agent-usage.ts:125-154` · function · ×2 files · ×2 uses

```ts
export function measureThreadAgent(session: string, engine: Pick<Engine, "resourceUsage">): ThreadMeasurement
```

Measures the launch of `session` as a thread of `engine`, from now on.

**`pinnedSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:198-201` · function · ×2 files · ×2 uses

```ts
export async function pinnedSlot(owner: SlotOwner): Promise<PiSlot | null>
```

The slot pinned to `owner`; null when none.

**`recordLaunch`** · `packages/agent-factory/src/pool/launch-record.ts:101-136` · function · ×2 files · ×2 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;
the answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

**`stuckTests`** · `packages/agent-factory/src/pool/test-streaks.ts:17-38` · function · ×2 files · ×2 uses

```ts
export function stuckTests(commands: readonly CommandFact[]): StuckTest[]
```

The open streaks of `commands` (any tasks, any order) that reached a report, one per task and test.

**`AGENT_BROWSER`** · `packages/agent-factory/src/pool/app-claims.ts:25` · constant · ×1 files · ×1 uses

```ts
export const AGENT_BROWSER
```

**`LaunchRecord`** · `packages/agent-factory/src/pool/launch-record.ts:47-50` · interface · ×1 files · ×2 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/pool/launch-record.ts:54` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```

**`RunEnd`** · `packages/agent-factory/src/pool/launch-record.ts:26-29` · interface · ×1 files · ×3 uses

```ts
export interface RunEnd
```

**`SlotLease`** · `packages/agent-factory/src/pool/pi-slots.ts:53-62` · interface · ×1 files · ×1 uses

```ts
export interface SlotLease
```

**`ThreadMeasurement`** · `packages/agent-factory/src/pool/agent-usage.ts:19-28` · interface · ×1 files · ×1 uses

```ts
export interface ThreadMeasurement
```

**`acquireReadingFolder`** · `packages/agent-factory/src/pool/reading-folders.ts:54-65` · function · ×1 files · ×1 uses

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

**`pinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:179-195` · function · ×1 files · ×1 uses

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

**`releaseApps`** · `packages/agent-factory/src/pool/app-claims.ts:111-122` · function · ×1 files · ×1 uses

```ts
export async function releaseApps(exec: Exec, folder: string): Promise<boolean>
```

Frees what `folder` has, a claim still running included, and closes its browser; false when it has nothing. After a failure the folder has nothing either: the pool takes the app back by itself.

**`runBooked`** · `packages/agent-factory/src/pool/core-budget.ts:256-278` · function · ×1 files · ×1 uses

```ts
export async function runBooked(argv: string[], request: CoreRequest, options: BookedOptions): Promise<MeasuredResult>
```

Runs `argv` measured on the cores of `request`, once they are free; at once and unbooked inside a booked command.

**`runBookedAttached`** · `packages/agent-factory/src/pool/core-budget.ts:284-322` · function · ×1 files · ×1 uses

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

**`unpinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:204-207` · function · ×1 files · ×1 uses

```ts
export async function unpinSlot(owner: SlotOwner): Promise<void>
```

Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap); nothing when none is pinned.

**`visitedApp`** · `packages/agent-factory/src/pool/app-claims.ts:100-108` · function · ×1 files · ×1 uses

```ts
export async function visitedApp(exec: Exec, folder: string): Promise<AppClaim | null>
```

The app `folder` has for its browser, null without one. Refused once the pool took it back.
