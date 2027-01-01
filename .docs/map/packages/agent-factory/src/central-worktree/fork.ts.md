# `packages/agent-factory/src/central-worktree/fork.ts`

Creates and cleans up a central branch with its worktree, as plans, waves and workspaces need it.

Consumes:
- Local git branches and the pinned or own worktree its branch kind prescribes

Provides:
- A new branch with its checkout; a failed fork leaves neither, or the thrown error names what could not be removed
- Clean-up that keeps a branch whose commits the target lacks, except a landed branch of a kind without a checkout, which is deleted

Facts:
- Undoing a failed fork frees the checkout but keeps a branch the fork only went on with (no `base`)
- A fork resolves its base locally and fetches nothing
- `busy` when no pi-slot is free within the machine's cap
- Nothing here locks: the caller holds its record's lock or claim around fork and clean-up

## Directory

- [`packages/agent-factory/src/central-worktree/`](../central-worktree.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](central.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`cleanUpCentral`](#interface-cleanUpCentral) | function | ×5 | ×4 | Frees the central worktree and deletes the branch, unless the target lacks commits of it (`isBranchKept`). | `packages/agent-factory/src/central-worktree/fork.ts:120-139` |
| [`forkCentral`](#interface-forkCentral) | function | ×5 | ×4 | Creates the branch at `base`, with its worktree, and runs `record` on it; answers what `record` does. | `packages/agent-factory/src/central-worktree/fork.ts:58-71` |
| [`removeLeftover`](#interface-removeLeftover) | function | ×3 | ×2 | Cleans up what a cut-off fork left under the name of a new central branch; `refused` when it holds work its target… | `packages/agent-factory/src/central-worktree/fork.ts:149-153` |
| [`detachOrphanedBranch`](#interface-detachOrphanedBranch) | function | ×2 | ×1 | Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave runner… | `packages/agent-factory/src/central-worktree/fork.ts:205-217` |
| [`isHeldByTarget`](#interface-isHeldByTarget) | function | ×2 | ×1 | Whether the target holds `commit` and every commit before it; a deleted target holds none. | `packages/agent-factory/src/central-worktree/fork.ts:156-158` |
| [`CentralFork`](#interface-CentralFork) | interface | ×1 | ×2 | The central branch to create; whether it gets a worktree says `rules.checkout`. | `packages/agent-factory/src/central-worktree/fork.ts:28-34` |
| [`CentralCleanUp`](#interface-CentralCleanUp) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/fork.ts:36-41` |
| [`CleanUpOptions`](#interface-CleanUpOptions) | interface | ×0 | ×0 |  | `packages/agent-factory/src/central-worktree/fork.ts:43-48` |

<a id="interface-cleanUpCentral"></a>

**`cleanUpCentral`** · `packages/agent-factory/src/central-worktree/fork.ts:120-139` · function · ×5 files · ×4 uses

```ts
export async function cleanUpCentral(central: CentralBranch, options: CleanUpOptions = {}): Promise<CentralCleanUp>
```

Frees the central worktree and deletes the branch, unless the target lacks commits of it (`isBranchKept`).
- Idempotent: what is gone already is no failure
- Uncommitted changes that git does not ignore are committed first, or `refused` with everything left as it was
- A worktree outside the pool stays with a branch that is kept
- Finds the worktree itself, so `central.worktree` may be null for what a cut-off fork left

<a id="interface-forkCentral"></a>

**`forkCentral`** · `packages/agent-factory/src/central-worktree/fork.ts:58-71` · function · ×5 files · ×4 uses

```ts
export async function forkCentral<Recorded>(fork: CentralFork, record: (central: CentralBranch) => Promise<Recorded>): Promise<Recorded>
```

Creates the branch at `base`, with its worktree, and runs `record` on it; answers what `record` does.
- `refused` for a branch that exists, `not_found` for an unknown base, `busy` without a free pi-slot
- A failure, also one of `record`, leaves neither branch nor worktree, or its error names what is left

<a id="interface-removeLeftover"></a>

**`removeLeftover`** · `packages/agent-factory/src/central-worktree/fork.ts:149-153` · function · ×3 files · ×2 uses

```ts
export async function removeLeftover(leftover: Omit<CentralBranch, "sources">): Promise<void>
```

Cleans up what a cut-off fork left under the name of a new central branch; `refused` when it holds work its target lacks.

<a id="interface-detachOrphanedBranch"></a>

**`detachOrphanedBranch`** · `packages/agent-factory/src/central-worktree/fork.ts:205-217` · function · ×2 files · ×1 uses

```ts
export async function detachOrphanedBranch(repo: string, branch: string): Promise<void>
```

Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave
runner died holding its review folder), so `git branch -D` may delete the branch.

<a id="interface-isHeldByTarget"></a>

**`isHeldByTarget`** · `packages/agent-factory/src/central-worktree/fork.ts:156-158` · function · ×2 files · ×1 uses

```ts
export async function isHeldByTarget({ repo, target }: Pick<CentralBranch, "repo" | "target">, commit: string): Promise<boolean>
```

Whether the target holds `commit` and every commit before it; a deleted target holds none.

<a id="interface-CentralFork"></a>

**`CentralFork`** · `packages/agent-factory/src/central-worktree/fork.ts:28-34` · interface · ×1 files · ×2 uses

```ts
export interface CentralFork extends Omit<CentralBranch, "worktree" | "sources">
```

The central branch to create; whether it gets a worktree says `rules.checkout`.

<a id="interface-CentralCleanUp"></a>

**`CentralCleanUp`** · `packages/agent-factory/src/central-worktree/fork.ts:36-41` · interface · ×0 files · ×0 uses

```ts
export interface CentralCleanUp
```

<a id="interface-CleanUpOptions"></a>

**`CleanUpOptions`** · `packages/agent-factory/src/central-worktree/fork.ts:43-48` · interface · ×0 files · ×0 uses

```ts
export interface CleanUpOptions
```
