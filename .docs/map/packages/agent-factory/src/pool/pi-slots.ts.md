# `packages/agent-factory/src/pool/pi-slots.ts`

Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict.

A pi-slot is a reusable git worktree with dependencies installed, in which a coder works. This registry caps how many exist across all repositories, leases them first come, first served, and recovers folders whose holder died. The same mechanics serve the separate pool of bare folders for reading agents; only pi-slots can be pinned, which lets a workspace hold one without a living process.

Consumes:
- The shared queue and pid locks of `pool.ts`
- Folder preparation and removal by `pi-slots-folder.ts`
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
- A save that fails while a dead holder's slot is reused removes the slot like a failed preparation; only during an eviction does the failure keep the folder. The acquire fails in both cases
- The lease names the holding process, not the agent: when that process dies the slot is free at once, and nothing here looks for an engine thread still working in the folder
- This module stops a slot's Pi host only when it removes the slot, not when it reuses one
- The cap is 2, 10 or 40 by memory (from 24 and 48 GiB) unless `FACTORY_PI_SLOTS` is a positive integer
- Each process works out the cap from its own environment: with different `FACTORY_PI_SLOTS` they apply different caps to the same pool, and a release under the smaller one can remove the freed slot
- A child agent, whose parent waits for it while holding a slot, never queues: it takes a free slot, evicts one, or gets a new one above the cap
- Releasing a slot removes it when the pool is above the cap and nobody waits
- An owner still written in an unheld, unpinned slot means its holder died without releasing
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
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](reading-folders.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lookPiSlots`](#interface-lookPiSlots) | function | ×9 | ×8 | The pool as it is, read without a lock. | `packages/agent-factory/src/pool/pi-slots.ts:335-337` |
| [`SlotOwner`](#interface-SlotOwner) | interface | ×8 | ×10 |  | `packages/agent-factory/src/pool/pi-slots.ts:44-47` |
| [`PiSlot`](#interface-PiSlot) | interface | ×6 | ×8 |  | `packages/agent-factory/src/pool/pi-slots.ts:37-42` |
| [`acquireSlot`](#interface-acquireSlot) | function | ×3 | ×3 | A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when… | `packages/agent-factory/src/pool/pi-slots.ts:160-162` |
| [`SlotLease`](#interface-SlotLease) | interface | ×2 | ×2 |  | `packages/agent-factory/src/pool/pi-slots.ts:49-53` |
| [`FolderPool`](#interface-FolderPool) | interface | ×1 | ×1 | What one pool of leased worktree folders has of its own. | `packages/agent-factory/src/pool/pi-slots.ts:75-84` |
| [`PiSlotsLook`](#interface-PiSlotsLook) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots.ts:58-62` |
| [`SaveDeadHolderWork`](#interface-SaveDeadHolderWork) | type | ×1 | ×2 | Saves what `deadHolder`, which died holding `slot` without `release`, left in its folder; throws to keep the folder. | `packages/agent-factory/src/pool/pi-slots.ts:56` |
| [`leaseFolder`](#interface-leaseFolder) | function | ×1 | ×1 | `acquireSlot` for any pool of folders. | `packages/agent-factory/src/pool/pi-slots.ts:165-172` |
| [`lookFolders`](#interface-lookFolders) | function | ×1 | ×1 | `lookPiSlots` for any pool of folders. | `packages/agent-factory/src/pool/pi-slots.ts:340-351` |
| [`piSlotCap`](#interface-piSlotCap) | function | ×1 | ×1 | The machine-wide number of pi-slot folders: `FACTORY_PI_SLOTS` when a positive integer, else by memory. | `packages/agent-factory/src/pool/pi-slots.ts:108-110` |
| [`pinSlot`](#interface-pinSlot) | function | ×1 | ×1 | Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the… | `packages/agent-factory/src/pool/pi-slots.ts:175-191` |
| [`unpinSlot`](#interface-unpinSlot) | function | ×1 | ×2 | Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap);… | `packages/agent-factory/src/pool/pi-slots.ts:200-203` |
| [`FolderRequest`](#interface-FolderRequest) | interface | ×0 | ×0 | What a lease asks for; `acquireSlot` explains the fields. | `packages/agent-factory/src/pool/pi-slots.ts:87-96` |
| [`pinnedSlot`](#interface-pinnedSlot) | function | ×0 | ×0 | The slot pinned to `owner`; null when none. | `packages/agent-factory/src/pool/pi-slots.ts:194-197` |

<a id="interface-lookPiSlots"></a>

**`lookPiSlots`** · `packages/agent-factory/src/pool/pi-slots.ts:335-337` · function · ×9 files · ×8 uses

```ts
export async function lookPiSlots(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock.

<a id="interface-SlotOwner"></a>

**`SlotOwner`** · `packages/agent-factory/src/pool/pi-slots.ts:44-47` · interface · ×8 files · ×10 uses

```ts
export interface SlotOwner
```

<a id="interface-PiSlot"></a>

**`PiSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:37-42` · interface · ×6 files · ×8 uses

```ts
export interface PiSlot
```

<a id="interface-acquireSlot"></a>

**`acquireSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:160-162` · function · ×3 files · ×3 uses

```ts
export async function acquireSlot(input: FolderRequest): Promise<SlotLease | null>
```

A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when
`stop()` turned true while queued. A `child` never queues, so it never gets null. `prefer`: the folder of the slot
to take while free. `saveDeadHolderWork` runs on every slot whose holder died, also on one evicted for this lease.
`dependencies`: the links the folder's `.deps/` holds (absent: none).

<a id="interface-SlotLease"></a>

**`SlotLease`** · `packages/agent-factory/src/pool/pi-slots.ts:49-53` · interface · ×2 files · ×2 uses

```ts
export interface SlotLease
```

<a id="interface-FolderPool"></a>

**`FolderPool`** · `packages/agent-factory/src/pool/pi-slots.ts:75-84` · interface · ×1 files · ×1 uses

```ts
export interface FolderPool
```

What one pool of leased worktree folders has of its own.

<a id="interface-PiSlotsLook"></a>

**`PiSlotsLook`** · `packages/agent-factory/src/pool/pi-slots.ts:58-62` · interface · ×1 files · ×1 uses

```ts
export interface PiSlotsLook
```

<a id="interface-SaveDeadHolderWork"></a>

**`SaveDeadHolderWork`** · `packages/agent-factory/src/pool/pi-slots.ts:56` · type · ×1 files · ×2 uses

```ts
export type SaveDeadHolderWork
```

Saves what `deadHolder`, which died holding `slot` without `release`, left in its folder; throws to keep the folder.

<a id="interface-leaseFolder"></a>

**`leaseFolder`** · `packages/agent-factory/src/pool/pi-slots.ts:165-172` · function · ×1 files · ×1 uses

```ts
export async function leaseFolder(folders: FolderPool, input: FolderRequest): Promise<SlotLease | null>
```

`acquireSlot` for any pool of folders.

<a id="interface-lookFolders"></a>

**`lookFolders`** · `packages/agent-factory/src/pool/pi-slots.ts:340-351` · function · ×1 files · ×1 uses

```ts
export async function lookFolders(folders: FolderPool): Promise<PiSlotsLook>
```

`lookPiSlots` for any pool of folders.

<a id="interface-piSlotCap"></a>

**`piSlotCap`** · `packages/agent-factory/src/pool/pi-slots.ts:108-110` · function · ×1 files · ×1 uses

```ts
export function piSlotCap(env: Record<string, string | undefined>, memoryBytes: number): number
```

The machine-wide number of pi-slot folders: `FACTORY_PI_SLOTS` when a positive integer, else by memory.

<a id="interface-pinSlot"></a>

**`pinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:175-191` · function · ×1 files · ×1 uses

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

**`unpinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:200-203` · function · ×1 files · ×2 uses

```ts
export async function unpinSlot(owner: SlotOwner): Promise<void>
```

Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap); nothing when none is pinned.

<a id="interface-FolderRequest"></a>

**`FolderRequest`** · `packages/agent-factory/src/pool/pi-slots.ts:87-96` · interface · ×0 files · ×0 uses

```ts
export interface FolderRequest
```

What a lease asks for; `acquireSlot` explains the fields.

<a id="interface-pinnedSlot"></a>

**`pinnedSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:194-197` · function · ×0 files · ×0 uses

```ts
export async function pinnedSlot(owner: SlotOwner): Promise<PiSlot | null>
```

The slot pinned to `owner`; null when none.
