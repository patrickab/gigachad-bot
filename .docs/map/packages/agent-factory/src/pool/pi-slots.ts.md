# `packages/agent-factory/src/pool/pi-slots.ts`

Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict.

Coders, workspaces and wave reviews run in a pi-slot, a reusable worktree with a warm Pi process. This registry caps how many exist across all repositories, leases them first come, first served, and recovers folders whose holder died. The same mechanics serve the separate pool of reading folders; only pi-slots can be pinned, which lets a workspace hold one without a living process.

Consumes:
- The shared queue and pid locks of pool.ts
- Folder preparation and removal by pi-slots-folder.ts
- A callback from the acquirer that saves the work a dead holder left behind
- The machine's total memory, or `FACTORY_PI_SLOTS`, for the cap

Provides:
- A lease on a folder at the wanted checkout, or nothing when the caller stopped waiting
- A pin that holds a slot for its owner until it is unpinned; it never queues and never goes above the cap
- A lock-free look at slots, owners and waiters
- The same lease and look for any pool described by its state directory, folder name prefix, cap and way to prepare a folder

Invariants:
- Every choice, eviction and shrink happens under the pool lock; folder preparation runs outside it while the lease is held
- A dead holder's work is given to the acquirer's callback before its folder is reset or evicted
- A pinned slot counts in the cap but is never chosen, evicted, reset or removed
- A new slot's state is written before its folder exists, so folders never pass the cap unnoticed
- The pin is written and the lease unlocked under the pool lock, since a chooser reads states before it takes a lease
- Two pools never share a state directory or a folder name prefix: each counts, evicts and queues only its own folders

State:
- Per slot a folder under `<factory home>/pi-slots/` (another pool: its own directory) with `slot.json`, the `lease` lock and the host's files, beside the pool's lock and queue

Facts:
- The lease names the holding runner process, not the agent: when that process dies the slot is free at once, and nothing here looks for an engine thread still working in the folder
- Reusing a dead holder's slot does not stop the folder's Pi host first; only removing a slot does
- The cap is 2, 10 or 30 by memory (from 24 and 48 GiB) unless `FACTORY_PI_SLOTS` is a positive integer
- The cap is worked out by each process from its own environment: processes with different `FACTORY_PI_SLOTS` apply different caps to the same pool, and a release under the smaller one removes slots
- A child agent, whose parent waits for it while holding a slot, never queues and may get a slot above the cap: queueing could deadlock
- Releasing a slot removes it when the pool is above the cap and nobody waits
- An owner still written in an unheld, unpinned slot means its holder died without releasing
- Without a preferred folder the first free slot of the repository is taken, whether or not its Pi process is still warm
- A failed preparation removes the slot, so the next acquirer starts from a new folder
- A pin can take a just-freed slot ahead of waiters
- Freeing a slot also releases the apps its agent claimed; a failure there is only logged

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](app-claims.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pool.ts`](pool.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lookPiSlots`](#interface-lookPiSlots) | function | ×9 | ×8 | The pool as it is, read without a lock. | `packages/agent-factory/src/pool/pi-slots.ts:305-316` |
| [`PiSlot`](#interface-PiSlot) | interface | ×6 | ×8 |  | `packages/agent-factory/src/pool/pi-slots.ts:35-40` |
| [`SlotOwner`](#interface-SlotOwner) | interface | ×3 | ×3 |  | `packages/agent-factory/src/pool/pi-slots.ts:42-45` |
| [`acquireSlot`](#interface-acquireSlot) | function | ×3 | ×3 | A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when… | `packages/agent-factory/src/pool/pi-slots.ts:128-144` |
| [`SaveDeadHolderWork`](#interface-SaveDeadHolderWork) | type | ×1 | ×1 | Saves what `deadHolder`, which died holding `slot` without `release`, left in its folder; throws to keep the folder. | `packages/agent-factory/src/pool/pi-slots.ts:54` |
| [`SlotLease`](#interface-SlotLease) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots.ts:47-51` |
| [`piSlotCap`](#interface-piSlotCap) | function | ×1 | ×1 | The machine-wide number of pi-slot folders: `FACTORY_PI_SLOTS` when a positive integer, else by memory. | `packages/agent-factory/src/pool/pi-slots.ts:82-84` |
| [`pinSlot`](#interface-pinSlot) | function | ×1 | ×1 | Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the… | `packages/agent-factory/src/pool/pi-slots.ts:147-163` |
| [`unpinSlot`](#interface-unpinSlot) | function | ×1 | ×2 | Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap);… | `packages/agent-factory/src/pool/pi-slots.ts:172-175` |
| [`PiSlotsLook`](#interface-PiSlotsLook) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pool/pi-slots.ts:56-60` |
| [`pinnedSlot`](#interface-pinnedSlot) | function | ×0 | ×0 | The slot pinned to `owner`; null when none. | `packages/agent-factory/src/pool/pi-slots.ts:166-169` |

<a id="interface-lookPiSlots"></a>

**`lookPiSlots`** · `packages/agent-factory/src/pool/pi-slots.ts:305-316` · function · ×9 files · ×8 uses

```ts
export async function lookPiSlots(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock.

<a id="interface-PiSlot"></a>

**`PiSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:35-40` · interface · ×6 files · ×8 uses

```ts
export interface PiSlot
```

<a id="interface-SlotOwner"></a>

**`SlotOwner`** · `packages/agent-factory/src/pool/pi-slots.ts:42-45` · interface · ×3 files · ×3 uses

```ts
export interface SlotOwner
```

<a id="interface-acquireSlot"></a>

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

<a id="interface-SaveDeadHolderWork"></a>

**`SaveDeadHolderWork`** · `packages/agent-factory/src/pool/pi-slots.ts:54` · type · ×1 files · ×1 uses

```ts
export type SaveDeadHolderWork
```

Saves what `deadHolder`, which died holding `slot` without `release`, left in its folder; throws to keep the folder.

<a id="interface-SlotLease"></a>

**`SlotLease`** · `packages/agent-factory/src/pool/pi-slots.ts:47-51` · interface · ×1 files · ×1 uses

```ts
export interface SlotLease
```

<a id="interface-piSlotCap"></a>

**`piSlotCap`** · `packages/agent-factory/src/pool/pi-slots.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function piSlotCap(env: Record<string, string | undefined>, memoryBytes: number): number
```

The machine-wide number of pi-slot folders: `FACTORY_PI_SLOTS` when a positive integer, else by memory.

<a id="interface-pinSlot"></a>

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

<a id="interface-unpinSlot"></a>

**`unpinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:172-175` · function · ×1 files · ×2 uses

```ts
export async function unpinSlot(owner: SlotOwner): Promise<void>
```

Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap); nothing when none is pinned.

<a id="interface-PiSlotsLook"></a>

**`PiSlotsLook`** · `packages/agent-factory/src/pool/pi-slots.ts:56-60` · interface · ×0 files · ×0 uses

```ts
export interface PiSlotsLook
```

<a id="interface-pinnedSlot"></a>

**`pinnedSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:166-169` · function · ×0 files · ×0 uses

```ts
export async function pinnedSlot(owner: SlotOwner): Promise<PiSlot | null>
```

The slot pinned to `owner`; null when none.
