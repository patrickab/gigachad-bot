# `packages/agent-factory/src/pool/pi-slots.ts`

Hands out the machine's limited set of agent work folders: who holds each, who waits, and which one to reuse or evict.

A pi-slot is a reusable git worktree with dependencies installed, in which a coder works. This registry caps how many exist across all repositories, leases them first come, first served, and recovers folders whose holder died or could not save its work. The same mechanics serve the separate pool of bare folders for reading agents; only pi-slots can be pinned, which lets a workspace hold one without a living process.

Consumes:
- The shared queue and pid locks of `memory-store/slot-pool`
- Folder preparation and removal by `pi-slots-folder.ts`
- A callback from the acquirer that saves the work a dead holder left behind; it throws to keep the folder
- The cap `agentSlots` of the machine's settings file (package `machine-settings`)

Provides:
- A lease on a folder at the wanted checkout, or nothing when the caller stopped waiting
- A second way to give a lease up, for a holder that could not save its work: its apps are freed and the slot is left as a dead holder's, also above the cap
- A pin that holds a slot for its owner until it is unpinned; it never queues and never goes above the cap
- A lock-free look at slots, owners and waiters
- The same lease and look for any pool described by its state directory, folder name prefix, cap and way to prepare a folder

Invariants:
- Every choice, eviction and shrink happens under the pool lock; folder preparation runs outside it while the lease is held
- A dead holder's work is given to the acquirer's callback before its folder is reset or evicted
- A pinned slot counts in the cap but is never chosen, evicted, reset or removed
- A new slot's state is written before its folder exists, so folders never pass the cap unnoticed
- A pin, and a slot given back to its dead holder, is written and its lease unlocked under the pool lock, since a chooser reads states before it takes a lease
- Two pools never share a state directory or a folder name prefix: each counts, evicts and queues only its own folders
- Only a missing record or state folder means there is no slot; any other failed read of a record fails the call, so a slot's folder is never taken for new

State:
- Per slot a folder under `<factory home>/pi-slots/` (another pool: its own directory) with `slot.json` and the `lease` lock, beside the pool's lock and queue

Facts:
- A freed slot has no owner, so no work is saved from it: whoever frees it must have committed the work before
- When the callback throws, on reuse as on eviction, the folder and its work stay, `slot.json` names the dead holder, the lease is free and the acquire fails naming the folder. A lasting cause, such as a stale `index.lock`, fails every acquire that picks this slot until someone removes it
- An unreadable or unparsable `slot.json` fails leases and looks of its pool with an error naming the file
- The lease names the holding process, not the agent: when that process dies the slot is free at once, and nothing here looks for an engine thread still working in the folder
- The cap is read at each use, so a changed machine file acts on the next call, and an invalid one fails every use of the pool
- A child agent, whose parent waits for it while holding a slot, never queues: it takes a free slot, evicts one, or gets a new one above the cap
- Releasing a slot removes it when the pool is above the cap and nobody waits
- An owner still written in an unheld, unpinned slot means its holder died without releasing or gave it up with unsaved work; a `pinned` mark without an owner is no pin and leaves the slot free
- A preparation that fails after the dead holder's work was saved removes the slot, so the next acquirer starts from a new folder
- A pin can take a just-freed slot ahead of waiters
- Freeing a slot also releases the apps its agent claimed; a failure there is only logged

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](app-claims.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](pi-slots-folder.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](../central-worktree/central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/fork.ts`](../central-worktree/fork.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/reading-folders.ts`](reading-folders.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](../task/core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](../workspace/workspace-turns.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SlotOwner`](#interface-SlotOwner) | interface | ×8 | ×11 |  | `packages/agent-factory/src/pool/pi-slots.ts:50-53` |
| [`lookPiSlots`](#interface-lookPiSlots) | function | ×8 | ×8 | The pool as it is, read without a lock. | `packages/agent-factory/src/pool/pi-slots.ts:371-373` |
| [`PiSlot`](#interface-PiSlot) | interface | ×7 | ×9 |  | `packages/agent-factory/src/pool/pi-slots.ts:44-48` |
| [`SlotLease`](#interface-SlotLease) | interface | ×3 | ×4 |  | `packages/agent-factory/src/pool/pi-slots.ts:55-64` |
| [`acquireSlot`](#interface-acquireSlot) | function | ×3 | ×3 | A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when… | `packages/agent-factory/src/pool/pi-slots.ts:177-179` |
| [`pinnedSlot`](#interface-pinnedSlot) | function | ×2 | ×2 | The slot pinned to `owner`; null when none. | `packages/agent-factory/src/pool/pi-slots.ts:211-214` |
| [`FolderPool`](#interface-FolderPool) | interface | ×1 | ×1 | What one pool of leased worktree folders has of its own. | `packages/agent-factory/src/pool/pi-slots.ts:86-95` |
| [`PiSlotsLook`](#interface-PiSlotsLook) | interface | ×1 | ×1 |  | `packages/agent-factory/src/pool/pi-slots.ts:69-73` |
| [`SaveDeadHolderWork`](#interface-SaveDeadHolderWork) | type | ×1 | ×2 | Saves what `deadHolder`, which gave up `slot` without `release`, left in its folder; throws to keep the folder. | `packages/agent-factory/src/pool/pi-slots.ts:67` |
| [`leaseFolder`](#interface-leaseFolder) | function | ×1 | ×1 | `acquireSlot` for any pool of folders. | `packages/agent-factory/src/pool/pi-slots.ts:182-189` |
| [`lookFolders`](#interface-lookFolders) | function | ×1 | ×1 | `lookPiSlots` for any pool of folders. | `packages/agent-factory/src/pool/pi-slots.ts:376-387` |
| [`pinSlot`](#interface-pinSlot) | function | ×1 | ×1 | Leases a slot of `repo` at `checkout` at once and pins it to `owner`; null when no slot is free or evictable within the… | `packages/agent-factory/src/pool/pi-slots.ts:192-208` |
| [`unpinSlot`](#interface-unpinSlot) | function | ×1 | ×1 | Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap);… | `packages/agent-factory/src/pool/pi-slots.ts:217-220` |
| [`FolderRequest`](#interface-FolderRequest) | interface | ×0 | ×0 | What a lease asks for; `acquireSlot` explains the fields. | `packages/agent-factory/src/pool/pi-slots.ts:98-107` |

<a id="interface-SlotOwner"></a>

**`SlotOwner`** · `packages/agent-factory/src/pool/pi-slots.ts:50-53` · interface · ×8 files · ×11 uses

```ts
export interface SlotOwner
```

<a id="interface-lookPiSlots"></a>

**`lookPiSlots`** · `packages/agent-factory/src/pool/pi-slots.ts:371-373` · function · ×8 files · ×8 uses

```ts
export async function lookPiSlots(): Promise<PiSlotsLook>
```

The pool as it is, read without a lock.

<a id="interface-PiSlot"></a>

**`PiSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:44-48` · interface · ×7 files · ×9 uses

```ts
export interface PiSlot
```

<a id="interface-SlotLease"></a>

**`SlotLease`** · `packages/agent-factory/src/pool/pi-slots.ts:55-64` · interface · ×3 files · ×4 uses

```ts
export interface SlotLease
```

<a id="interface-acquireSlot"></a>

**`acquireSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:177-179` · function · ×3 files · ×3 uses

```ts
export async function acquireSlot(input: FolderRequest): Promise<SlotLease | null>
```

A lease on a slot of `repo` whose folder is at exactly `checkout`, once this owner's queue turn came; null when
`stop()` turned true while queued. A `child` never queues, so it never gets null. `prefer`: the folder of the slot
to take while free. `saveDeadHolderWork` runs on every slot whose holder died, also on one evicted for this lease.
`dependencies`: the links the folder's `.deps/` holds (absent: none).

<a id="interface-pinnedSlot"></a>

**`pinnedSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:211-214` · function · ×2 files · ×2 uses

```ts
export async function pinnedSlot(owner: SlotOwner): Promise<PiSlot | null>
```

The slot pinned to `owner`; null when none.

<a id="interface-FolderPool"></a>

**`FolderPool`** · `packages/agent-factory/src/pool/pi-slots.ts:86-95` · interface · ×1 files · ×1 uses

```ts
export interface FolderPool
```

What one pool of leased worktree folders has of its own.

<a id="interface-PiSlotsLook"></a>

**`PiSlotsLook`** · `packages/agent-factory/src/pool/pi-slots.ts:69-73` · interface · ×1 files · ×1 uses

```ts
export interface PiSlotsLook
```

<a id="interface-SaveDeadHolderWork"></a>

**`SaveDeadHolderWork`** · `packages/agent-factory/src/pool/pi-slots.ts:67` · type · ×1 files · ×2 uses

```ts
export type SaveDeadHolderWork
```

Saves what `deadHolder`, which gave up `slot` without `release`, left in its folder; throws to keep the folder.

<a id="interface-leaseFolder"></a>

**`leaseFolder`** · `packages/agent-factory/src/pool/pi-slots.ts:182-189` · function · ×1 files · ×1 uses

```ts
export async function leaseFolder(folders: FolderPool, input: FolderRequest): Promise<SlotLease | null>
```

`acquireSlot` for any pool of folders.

<a id="interface-lookFolders"></a>

**`lookFolders`** · `packages/agent-factory/src/pool/pi-slots.ts:376-387` · function · ×1 files · ×1 uses

```ts
export async function lookFolders(folders: FolderPool): Promise<PiSlotsLook>
```

`lookPiSlots` for any pool of folders.

<a id="interface-pinSlot"></a>

**`pinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:192-208` · function · ×1 files · ×1 uses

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

**`unpinSlot`** · `packages/agent-factory/src/pool/pi-slots.ts:217-220` · function · ×1 files · ×1 uses

```ts
export async function unpinSlot(owner: SlotOwner): Promise<void>
```

Frees the slot pinned to `owner` as a lease's release does (checkout detached, owner cleared, shrink to the cap); nothing when none is pinned.

<a id="interface-FolderRequest"></a>

**`FolderRequest`** · `packages/agent-factory/src/pool/pi-slots.ts:98-107` · interface · ×0 files · ×0 uses

```ts
export interface FolderRequest
```

What a lease asks for; `acquireSlot` explains the fields.
