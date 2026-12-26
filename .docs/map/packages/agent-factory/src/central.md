# `packages/agent-factory/src/central`

Defines the long-lived branch on which a plan, wave or chat collects its work, and the rules in which they differ.

A central branch is forked from a target branch, collects work, is kept up with that target and lands on it as a whole. Plans, waves and chat workspaces each have one, and this directory is the single place that states the shared terms and the points in which the kinds are treated differently, each with its reason. It creates such a branch with the worktree its kind gets, undoing a creation that failed halfway, and removes it without dropping work the target lacks. What one kind alone knows, such as its records and messages, stays in that kind's own directory and is handed in by the caller.

When a target moved or its checks passed, `sync.ts` starts a background run that offers the target's tip to every branch below it, then theirs to the ones below them. `proof.ts` proves in a background run that a tip passes its merge checks, and only a proven tip of the branch the run starts at is merged; a branch that conflicts or fails holds back no other, and its landing meets the conflict again. A landing (`land.ts`) goes through the guarded merge that tasks use, with the options the kind's rules select; a conflict or failing check comes back as a value with the target unmoved. The caller then records its landing and asks for what follows it: telling the branches below the target, the push and the repository's after-landing commands, each only where the rules say so. The push and those commands are one step in `land.ts`, which a task outside a wave uses for its landing too.

## Boundaries

- Code outside this directory imports from `central.ts` alone; the files behind it take only types from it, else its re-exports close an import cycle
- Imports nothing from `plan/`, `wave/` or `workspace/`; those import this directory. Tests and the test kit are exempt: the kit makes each kind's real record
- Shared code reads a difference between kinds from the branch's rules, never from its kind

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`central-test-kit.ts`](central/central-test-kit.ts.md) | Makes a central branch of any kind in a test's temporary repository, for rule cases that run against all three… |
| [`central.ts`](central/central.ts.md)                   | Central branches (contract central-branch): the one home of the concept, its terms and the rules its kinds differ in. |
| [`fork.ts`](central/fork.ts.md)                         | Creates and removes central branches (contract central-branch): `forkCentral` and `cleanUpCentral`, for every kind. |
| [`land.ts`](central/land.ts.md)                         | Lands a central branch on its target (contract central-branch), and does what follows a landing: tells what lands on… |
| [`proof.ts`](central/proof.ts.md)                       | Runs a branch's blocking checks on its tip in the background and records whether work may build on it. |
| [`sync.ts`](central/sync.ts.md)                         | Brings the factory's long-lived branches up to date with the branch they will land on, without a model. |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Imported by

- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`targetMoved`](central/sync.ts.md#interface-targetMoved) | re-export | ×8 | ×8 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:189` |
| [`targetMoved`](central/sync.ts.md#interface-targetMoved) | function | ×8 | ×8 | Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.… | `packages/agent-factory/src/central/sync.ts:274-286` |
| [`ProofView`](central/proof.ts.md#interface-ProofView) | re-export | ×6 | ×9 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:177` |
| [`ProofView`](central/proof.ts.md#interface-ProofView) | interface | ×6 | ×9 |  | `packages/agent-factory/src/central/proof.ts:63-73` |
| [`proofView`](central/proof.ts.md#interface-proofView) | re-export | ×6 | ×7 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:168` |
| [`proofView`](central/proof.ts.md#interface-proofView) | function | ×6 | ×7 |  | `packages/agent-factory/src/central/proof.ts:140-142` |
| [`CentralBranch`](central/central.ts.md#interface-CentralBranch) | interface | ×4 | ×5 | One central branch, whatever its kind. | `packages/agent-factory/src/central/central.ts:28-39` |
| [`LandedCommits`](central/proof.ts.md#interface-LandedCommits) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:175` |
| [`LandedCommits`](central/proof.ts.md#interface-LandedCommits) | interface | ×4 | ×4 | Which commits the factory's own landings produced, read from records of higher areas. | `packages/agent-factory/src/central/proof.ts:76-81` |
| [`RULES`](central/central.ts.md#interface-RULES) | constant | ×4 | ×6 |  | `packages/agent-factory/src/central/central.ts:113-141` |
| [`SyncHooks`](central/sync.ts.md#interface-SyncHooks) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:192` |
| [`SyncHooks`](central/sync.ts.md#interface-SyncHooks) | interface | ×4 | ×4 | What a kind hands in for its central branches. | `packages/agent-factory/src/central/sync.ts:189-202` |
| [`SyncRecords`](central/sync.ts.md#interface-SyncRecords) | re-export | ×4 | ×7 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:193` |
| [`SyncRecords`](central/sync.ts.md#interface-SyncRecords) | interface | ×4 | ×7 | What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in. | `packages/agent-factory/src/central/sync.ts:291-295` |
| [`cleanUpCentral`](central/fork.ts.md#interface-cleanUpCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`cleanUpCentral`](central/fork.ts.md#interface-cleanUpCentral) | function | ×4 | ×4 | Frees the central worktree and deletes the branch, unless the target lacks commits of it (`isBranchKept`). | `packages/agent-factory/src/central/fork.ts:123-140` |
| [`proveCentral`](central/proof.ts.md#interface-proveCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:170` |
| [`proveCentral`](central/proof.ts.md#interface-proveCentral) | function | ×4 | ×4 | The id of the proof of `branch`'s tip `commit`; null when it is green without one (`needsProof`). | `packages/agent-factory/src/central/proof.ts:231-236` |
| [`syncCentral`](central/sync.ts.md#interface-syncCentral) | re-export | ×4 | ×5 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:184` |
| [`syncCentral`](central/sync.ts.md#interface-syncCentral) | function | ×4 | ×5 | Merges the target's tip, or `sourceCommit` of it, into the central branch. | `packages/agent-factory/src/central/sync.ts:61-63` |
| [`tipOf`](central/sync.ts.md#interface-tipOf) | re-export | ×4 | ×9 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:190` |
| [`tipOf`](central/sync.ts.md#interface-tipOf) | function | ×4 | ×9 | The commit `branch` of `repo` points at. | `packages/agent-factory/src/central/sync.ts:41-43` |
| [`affectedFiles`](central/sync.ts.md#interface-affectedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:180` |
| [`affectedFiles`](central/sync.ts.md#interface-affectedFiles) | function | ×3 | ×4 | The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file… | `packages/agent-factory/src/central/sync.ts:311-318` |
| [`changedFiles`](central/sync.ts.md#interface-changedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:181` |
| [`changedFiles`](central/sync.ts.md#interface-changedFiles) | function | ×3 | ×4 | Files `from..to` changes, sorted. | `packages/agent-factory/src/central/sync.ts:298-300` |
| [`followLanding`](central/land.ts.md#interface-followLanding) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`followLanding`](central/land.ts.md#interface-followLanding) | function | ×3 | ×3 | What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when… | `packages/agent-factory/src/central/land.ts:163-173` |
| [`forkCentral`](central/fork.ts.md#interface-forkCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`forkCentral`](central/fork.ts.md#interface-forkCentral) | function | ×3 | ×3 | Creates the branch at `base`, with its worktree, and runs `record` on it; answers what `record` does, else the branch. | `packages/agent-factory/src/central/fork.ts:57` |
| [`landCentral`](central/land.ts.md#interface-landCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`landCentral`](central/land.ts.md#interface-landCentral) | function | ×3 | ×3 | Lands `central` on its target. | `packages/agent-factory/src/central/land.ts:73-100` |
| [`proofRests`](central/proof.ts.md#interface-proofRests) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:164` |
| [`proofRests`](central/proof.ts.md#interface-proofRests) | function | ×3 | ×3 | It ends no more by itself: ended, or interrupted. | `packages/agent-factory/src/central/proof.ts:177-179` |
| [`syncMessage`](central/sync.ts.md#interface-syncMessage) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:186` |
| [`syncMessage`](central/sync.ts.md#interface-syncMessage) | function | ×3 | ×3 | The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged in… | `packages/agent-factory/src/central/sync.ts:333-345` |
| [`CentralSync`](central/central.ts.md#interface-CentralSync) | interface | ×2 | ×2 |  | `packages/agent-factory/src/central/central.ts:143-154` |
| [`isPublished`](central/land.ts.md#interface-isPublished) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`isPublished`](central/land.ts.md#interface-isPublished) | function | ×2 | ×2 | Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`). | `packages/agent-factory/src/central/land.ts:176-178` |
| [`proofKind`](central/proof.ts.md#interface-proofKind) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:162` |
| [`proofKind`](central/proof.ts.md#interface-proofKind) | constant | ×2 | ×2 | A proof as a detached job. | `packages/agent-factory/src/central/proof.ts:130-138` |
| [`proofNeedsAttention`](central/proof.ts.md#interface-proofNeedsAttention) | re-export | ×2 | ×3 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:163` |
| [`proofNeedsAttention`](central/proof.ts.md#interface-proofNeedsAttention) | function | ×2 | ×3 | It waits for the supervisor: `failing` or interrupted. | `packages/agent-factory/src/central/proof.ts:182-184` |
| [`removeLeftover`](central/fork.ts.md#interface-removeLeftover) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`removeLeftover`](central/fork.ts.md#interface-removeLeftover) | function | ×2 | ×2 | Cleans up what a cut-off fork left under the name of a new central branch; `refused` when it holds work its target… | `packages/agent-factory/src/central/fork.ts:150-154` |
| [`syncMoveError`](central/sync.ts.md#interface-syncMoveError) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:187` |
| [`syncMoveError`](central/sync.ts.md#interface-syncMoveError) | function | ×2 | ×2 |  | `packages/agent-factory/src/central/sync.ts:65-67` |
| [`touchedFiles`](central/sync.ts.md#interface-touchedFiles) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:191` |
| [`touchedFiles`](central/sync.ts.md#interface-touchedFiles) | function | ×2 | ×2 | Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. | `packages/agent-factory/src/central/sync.ts:303-305` |
| [`EndedProof`](central/proof.ts.md#interface-EndedProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:174` |
| [`EndedProof`](central/proof.ts.md#interface-EndedProof) | type | ×1 | ×1 | What `runProof` answers of the proof it ended. | `packages/agent-factory/src/central/proof.ts:125` |
| [`commitConflicts`](central/sync.ts.md#interface-commitConflicts) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:182` |
| [`commitConflicts`](central/sync.ts.md#interface-commitConflicts) | function | ×1 | ×1 | The files in which the commits of the worktree's HEAD conflict with `commit`, sorted. | `packages/agent-factory/src/central/sync.ts:129-132` |
| [`detachOrphanedBranch`](central/fork.ts.md#interface-detachOrphanedBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`detachOrphanedBranch`](central/fork.ts.md#interface-detachOrphanedBranch) | function | ×1 | ×1 | Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave runner… | `packages/agent-factory/src/central/fork.ts:212-226` |
| [`failingProof`](central/proof.ts.md#interface-failingProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:160` |
| [`failingProof`](central/proof.ts.md#interface-failingProof) | function | ×1 | ×1 | The latest failing proof of `commit` in `repo`, if one ended. | `packages/agent-factory/src/central/proof.ts:266-268` |
| [`findProof`](central/proof.ts.md#interface-findProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:161` |
| [`findProof`](central/proof.ts.md#interface-findProof) | function | ×1 | ×1 | The proof whose id is `id` or starts with it. | `packages/agent-factory/src/central/proof.ts:172-174` |
| [`isHeldByTarget`](central/fork.ts.md#interface-isHeldByTarget) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`isHeldByTarget`](central/fork.ts.md#interface-isHeldByTarget) | function | ×1 | ×1 | Whether the target holds `commit` and every commit before it; a deleted target holds none. | `packages/agent-factory/src/central/fork.ts:157-159` |
| [`markedFiles`](central/sync.ts.md#interface-markedFiles) | re-export | ×1 | ×2 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:183` |
| [`markedFiles`](central/sync.ts.md#interface-markedFiles) | function | ×1 | ×2 | The files of the worktree that hold conflict markers HEAD does not, sorted. | `packages/agent-factory/src/central/sync.ts:124-126` |
| [`proofsDir`](central/proof.ts.md#interface-proofsDir) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:165` |
| [`proofsDir`](central/proof.ts.md#interface-proofsDir) | function | ×1 | ×1 |  | `packages/agent-factory/src/central/proof.ts:93-95` |
| [`proofsOf`](central/proof.ts.md#interface-proofsOf) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:166` |
| [`proofsOf`](central/proof.ts.md#interface-proofsOf) | function | ×1 | ×1 | The views of the proofs Pi session `origin` declared. | `packages/agent-factory/src/central/proof.ts:187-189` |
| [`proofsOfCommit`](central/proof.ts.md#interface-proofsOfCommit) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:167` |
| [`proofsOfCommit`](central/proof.ts.md#interface-proofsOfCommit) | function | ×1 | ×1 |  | `packages/agent-factory/src/central/proof.ts:255-258` |
| [`proveBranch`](central/proof.ts.md#interface-proveBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:169` |
| [`proveBranch`](central/proof.ts.md#interface-proveBranch) | function | ×1 | ×1 | `gates.prove`: a new proof of `branch`'s tip in `repo` started, whatever proofs of it exist; answers its view. | `packages/agent-factory/src/central/proof.ts:220-224` |
| [`publishLanding`](central/land.ts.md#interface-publishLanding) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`publishLanding`](central/land.ts.md#interface-publishLanding) | function | ×1 | ×1 | Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in, and… | `packages/agent-factory/src/central/land.ts:148-157` |
| [`redProof`](central/proof.ts.md#interface-redProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:171` |
| [`redProof`](central/proof.ts.md#interface-redProof) | function | ×1 | ×1 | The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`proveCentral` would start one). | `packages/agent-factory/src/central/proof.ts:271-275` |
| [`runProof`](central/proof.ts.md#interface-runProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:172` |
| [`runProof`](central/proof.ts.md#interface-runProof) | function | ×1 | ×1 | Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end, which it… | `packages/agent-factory/src/central/proof.ts:323-371` |
| [`syncDependents`](central/sync.ts.md#interface-syncDependents) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:185` |
| [`syncDependents`](central/sync.ts.md#interface-syncDependents) | function | ×1 | ×1 | Offers what lands on `target` its green tip, then what lands on those whatever tip that leaves, recursively. | `packages/agent-factory/src/central/sync.ts:218-227` |
| [`syncWorktree`](central/sync.ts.md#interface-syncWorktree) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:188` |
| [`syncWorktree`](central/sync.ts.md#interface-syncWorktree) | function | ×1 | ×1 | Merges `commit` into the worktree `root`; null when HEAD holds it already, conflicts with it or a git operation is in… | `packages/agent-factory/src/central/sync.ts:158-177` |
| [`targetGate`](central/proof.ts.md#interface-targetGate) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:173` |
| [`targetGate`](central/proof.ts.md#interface-targetGate) | function | ×1 | ×1 | Whether `commit` of `target` may be merged into the branches below it. One that no landing produced is proven… | `packages/agent-factory/src/central/proof.ts:288-293` |

**`targetMoved`** · `packages/agent-factory/src/central/central.ts:189` · re-export · ×8 files · ×8 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-targetMoved)

**`targetMoved`** · `packages/agent-factory/src/central/sync.ts:274-286` · function · ×8 files · ×8 uses

```ts
export async function targetMoved(cwd: string, target: string, env: RunnerEnv = process.env, origin: string | null = null): Promise<void>
```

Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.
Session `origin` is told of the end of a proof the run starts.

**`ProofView`** · `packages/agent-factory/src/central/central.ts:177` · re-export · ×6 files · ×9 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-ProofView)

**`ProofView`** · `packages/agent-factory/src/central/proof.ts:63-73` · interface · ×6 files · ×9 uses

```ts
export interface ProofView extends ProofDeclaration
```

**`proofView`** · `packages/agent-factory/src/central/central.ts:168` · re-export · ×6 files · ×7 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proofView)

**`proofView`** · `packages/agent-factory/src/central/proof.ts:140-142` · function · ×6 files · ×7 uses

```ts
export async function proofView(id: string): Promise<ProofView>
```

**`CentralBranch`** · `packages/agent-factory/src/central/central.ts:28-39` · interface · ×4 files · ×5 uses

```ts
export interface CentralBranch
```

One central branch, whatever its kind.

**`LandedCommits`** · `packages/agent-factory/src/central/central.ts:175` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-LandedCommits)

**`LandedCommits`** · `packages/agent-factory/src/central/proof.ts:76-81` · interface · ×4 files · ×4 uses

```ts
export interface LandedCommits
```

Which commits the factory's own landings produced, read from records of higher areas.

**`RULES`** · `packages/agent-factory/src/central/central.ts:113-141` · constant · ×4 files · ×6 uses

```ts
export const RULES: Record<CentralKind, CentralRules>
```

**`SyncHooks`** · `packages/agent-factory/src/central/central.ts:192` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-SyncHooks)

**`SyncHooks`** · `packages/agent-factory/src/central/sync.ts:189-202` · interface · ×4 files · ×4 uses

```ts
export interface SyncHooks
```

What a kind hands in for its central branches.

**`SyncRecords`** · `packages/agent-factory/src/central/central.ts:193` · re-export · ×4 files · ×7 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-SyncRecords)

**`SyncRecords`** · `packages/agent-factory/src/central/sync.ts:291-295` · interface · ×4 files · ×7 uses

```ts
export interface SyncRecords
```

What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in.

**`cleanUpCentral`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](central/fork.ts.md#interface-cleanUpCentral)

**`cleanUpCentral`** · `packages/agent-factory/src/central/fork.ts:123-140` · function · ×4 files · ×4 uses

```ts
export async function cleanUpCentral(central: CentralBranch, options: CleanUpOptions = {}): Promise<CentralCleanUp>
```

Frees the central worktree and deletes the branch, unless the target lacks commits of it (`isBranchKept`).
- Idempotent: what is gone already is no failure
- Uncommitted changes that git does not ignore are committed first, or `refused` with everything left as it was
- A worktree outside the pool stays with a branch that is kept
- Finds the worktree itself, so `central.worktree` may be null for what a cut-off fork left

**`proveCentral`** · `packages/agent-factory/src/central/central.ts:170` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proveCentral)

**`proveCentral`** · `packages/agent-factory/src/central/proof.ts:231-236` · function · ×4 files · ×4 uses

```ts
export async function proveCentral(repo: string, branch: string, commit: string, origin: string | null, env: RunnerEnv, options: ProofOptions = {}): Promise<string | null>
```

The id of the proof of `branch`'s tip `commit`; null when it is green without one (`needsProof`).
- A passed, flaky or running proof of the commit is reused, else a new one starts, its end told to session `origin`
- One lock per commit, so callers at the same moment share the proof

**`syncCentral`** · `packages/agent-factory/src/central/central.ts:184` · re-export · ×4 files · ×5 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-syncCentral)

**`syncCentral`** · `packages/agent-factory/src/central/sync.ts:61-63` · function · ×4 files · ×5 uses

```ts
export async function syncCentral(central: CentralBranch, sourceCommit?: string, proof?: SyncProof): Promise<CentralSync>
```

Merges the target's tip, or `sourceCommit` of it, into the central branch.
- With `proof` only a green commit is merged, else `deferred: "unproven"`; without, the commit as it is
- The caller holds what keeps its agents from writing meanwhile

**`tipOf`** · `packages/agent-factory/src/central/central.ts:190` · re-export · ×4 files · ×9 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-tipOf)

**`tipOf`** · `packages/agent-factory/src/central/sync.ts:41-43` · function · ×4 files · ×9 uses

```ts
export function tipOf(repo: string, branch: string): Promise<string>
```

The commit `branch` of `repo` points at.

**`affectedFiles`** · `packages/agent-factory/src/central/central.ts:180` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-affectedFiles)

**`affectedFiles`** · `packages/agent-factory/src/central/sync.ts:311-318` · function · ×3 files · ×4 uses

```ts
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]>
```

The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.

**`changedFiles`** · `packages/agent-factory/src/central/central.ts:181` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-changedFiles)

**`changedFiles`** · `packages/agent-factory/src/central/sync.ts:298-300` · function · ×3 files · ×4 uses

```ts
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]>
```

Files `from..to` changes, sorted.

**`followLanding`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/land.ts`](central/land.ts.md#interface-followLanding)

**`followLanding`** · `packages/agent-factory/src/central/land.ts:163-173` · function · ×3 files · ×3 uses

```ts
export async function followLanding(central: CentralBranch, commit: string, followUp: LandingFollowUp): Promise<PushOutcome | null>
```

What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when
nothing was to be pushed. Throws when the hook does not start; the landing stands.

**`forkCentral`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](central/fork.ts.md#interface-forkCentral)

**`forkCentral`** · `packages/agent-factory/src/central/fork.ts:57` · function · ×3 files · ×3 uses

```ts
export async function forkCentral(fork: CentralFork): Promise<CentralBranch>
```

Creates the branch at `base`, with its worktree, and runs `record` on it; answers what `record` does, else the branch.
- `refused` for a branch that exists, `not_found` for an unknown base, `busy` without a free pi-slot
- A failure, also one of `record`, leaves neither branch nor worktree

**`landCentral`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/land.ts`](central/land.ts.md#interface-landCentral)

**`landCentral`** · `packages/agent-factory/src/central/land.ts:73-100` · function · ×3 files · ×3 uses

```ts
export async function landCentral(central: CentralBranch, landing: CentralLanding): Promise<LandingOutcome>
```

Lands `central` on its target.

**`proofRests`** · `packages/agent-factory/src/central/central.ts:164` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proofRests)

**`proofRests`** · `packages/agent-factory/src/central/proof.ts:177-179` · function · ×3 files · ×3 uses

```ts
export function proofRests(view: ProofView): boolean
```

It ends no more by itself: ended, or interrupted.

**`syncMessage`** · `packages/agent-factory/src/central/central.ts:186` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-syncMessage)

**`syncMessage`** · `packages/agent-factory/src/central/sync.ts:333-345` · function · ×3 files · ×3 uses

```ts
export async function syncMessage({ cwd, from, to, files, conflicts }: SyncMessageInput, { servedSpecifications }: Pick<SyncRecords, "servedSpecifications">): Promise<string>
```

The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.

**`CentralSync`** · `packages/agent-factory/src/central/central.ts:143-154` · interface · ×2 files · ×2 uses

```ts
export interface CentralSync
```

**`isPublished`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/land.ts`](central/land.ts.md#interface-isPublished)

**`isPublished`** · `packages/agent-factory/src/central/land.ts:176-178` · function · ×2 files · ×2 uses

```ts
export async function isPublished(central: CentralBranch): Promise<boolean>
```

Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`).

**`proofKind`** · `packages/agent-factory/src/central/central.ts:162` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proofKind)

**`proofKind`** · `packages/agent-factory/src/central/proof.ts:130-138` · constant · ×2 files · ×2 uses

```ts
export const proofKind: JobKind<ProofRecord>
```

A proof as a detached job.

**`proofNeedsAttention`** · `packages/agent-factory/src/central/central.ts:163` · re-export · ×2 files · ×3 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proofNeedsAttention)

**`proofNeedsAttention`** · `packages/agent-factory/src/central/proof.ts:182-184` · function · ×2 files · ×3 uses

```ts
export function proofNeedsAttention(view: ProofView): boolean
```

It waits for the supervisor: `failing` or interrupted.

**`removeLeftover`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](central/fork.ts.md#interface-removeLeftover)

**`removeLeftover`** · `packages/agent-factory/src/central/fork.ts:150-154` · function · ×2 files · ×2 uses

```ts
export async function removeLeftover(leftover: CentralBranch): Promise<void>
```

Cleans up what a cut-off fork left under the name of a new central branch; `refused` when it holds work its target lacks.

**`syncMoveError`** · `packages/agent-factory/src/central/central.ts:187` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-syncMoveError)

**`syncMoveError`** · `packages/agent-factory/src/central/sync.ts:65-67` · function · ×2 files · ×2 uses

```ts
export function syncMoveError({ branch, target }: CentralBranch, output: string): FactoryError
```

**`touchedFiles`** · `packages/agent-factory/src/central/central.ts:191` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-touchedFiles)

**`touchedFiles`** · `packages/agent-factory/src/central/sync.ts:303-305` · function · ×2 files · ×2 uses

```ts
export async function touchedFiles(root: string, base: string): Promise<string[]>
```

Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted.

**`EndedProof`** · `packages/agent-factory/src/central/central.ts:174` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-EndedProof)

**`EndedProof`** · `packages/agent-factory/src/central/proof.ts:125` · type · ×1 files · ×1 uses

```ts
export type EndedProof
```

What `runProof` answers of the proof it ended.

**`commitConflicts`** · `packages/agent-factory/src/central/central.ts:182` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-commitConflicts)

**`commitConflicts`** · `packages/agent-factory/src/central/sync.ts:129-132` · function · ×1 files · ×1 uses

```ts
export async function commitConflicts(worktree: string, commit: string): Promise<string[]>
```

The files in which the commits of the worktree's HEAD conflict with `commit`, sorted.

**`detachOrphanedBranch`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](central/fork.ts.md#interface-detachOrphanedBranch)

**`detachOrphanedBranch`** · `packages/agent-factory/src/central/fork.ts:212-226` · function · ×1 files · ×1 uses

```ts
export async function detachOrphanedBranch(repo: string, branch: string): Promise<void>
```

Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave
runner died holding its review folder), so `git branch -D` may delete the branch.

**`failingProof`** · `packages/agent-factory/src/central/central.ts:160` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-failingProof)

**`failingProof`** · `packages/agent-factory/src/central/proof.ts:266-268` · function · ×1 files · ×1 uses

```ts
export async function failingProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo`, if one ended.

**`findProof`** · `packages/agent-factory/src/central/central.ts:161` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-findProof)

**`findProof`** · `packages/agent-factory/src/central/proof.ts:172-174` · function · ×1 files · ×1 uses

```ts
export async function findProof(id: string): Promise<string>
```

The proof whose id is `id` or starts with it.

**`isHeldByTarget`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](central/fork.ts.md#interface-isHeldByTarget)

**`isHeldByTarget`** · `packages/agent-factory/src/central/fork.ts:157-159` · function · ×1 files · ×1 uses

```ts
export async function isHeldByTarget({ repo, target }: Pick<CentralBranch, "repo" | "target">, commit: string): Promise<boolean>
```

Whether the target holds `commit` and every commit before it; a deleted target holds none.

**`markedFiles`** · `packages/agent-factory/src/central/central.ts:183` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-markedFiles)

**`markedFiles`** · `packages/agent-factory/src/central/sync.ts:124-126` · function · ×1 files · ×2 uses

```ts
export async function markedFiles(worktree: string): Promise<string[]>
```

The files of the worktree that hold conflict markers HEAD does not, sorted.

**`proofsDir`** · `packages/agent-factory/src/central/central.ts:165` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proofsDir)

**`proofsDir`** · `packages/agent-factory/src/central/proof.ts:93-95` · function · ×1 files · ×1 uses

```ts
export function proofsDir(): string
```

**`proofsOf`** · `packages/agent-factory/src/central/central.ts:166` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proofsOf)

**`proofsOf`** · `packages/agent-factory/src/central/proof.ts:187-189` · function · ×1 files · ×1 uses

```ts
export async function proofsOf(origin: string): Promise<ProofView[]>
```

The views of the proofs Pi session `origin` declared.

**`proofsOfCommit`** · `packages/agent-factory/src/central/central.ts:167` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proofsOfCommit)

**`proofsOfCommit`** · `packages/agent-factory/src/central/proof.ts:255-258` · function · ×1 files · ×1 uses

```ts
export async function proofsOfCommit(repo: string, commit: string): Promise<ProofView[]>
```

**`proveBranch`** · `packages/agent-factory/src/central/central.ts:169` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-proveBranch)

**`proveBranch`** · `packages/agent-factory/src/central/proof.ts:220-224` · function · ×1 files · ×1 uses

```ts
export async function proveBranch(repo: string, branch: string, origin: string | null, env: RunnerEnv): Promise<ProofView>
```

`gates.prove`: a new proof of `branch`'s tip in `repo` started, whatever proofs of it exist; answers its view.

**`publishLanding`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/land.ts`](central/land.ts.md#interface-publishLanding)

**`publishLanding`** · `packages/agent-factory/src/central/land.ts:148-157` · function · ×1 files · ×1 uses

```ts
export async function publishLanding(repo: string, target: string, commit: string, { config, env, plan = null, origin = null, skipsGates = false }: LandingFollowUp): Promise<Publication>
```

Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in,
and starts `hooks.after_land`. A hook that does not start is answered, not thrown: the push happened.

**`redProof`** · `packages/agent-factory/src/central/central.ts:171` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-redProof)

**`redProof`** · `packages/agent-factory/src/central/proof.ts:271-275` · function · ×1 files · ×1 uses

```ts
export async function redProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo` while no proof of it passed or runs (`proveCentral` would start one).

**`runProof`** · `packages/agent-factory/src/central/central.ts:172` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-runProof)

**`runProof`** · `packages/agent-factory/src/central/proof.ts:323-371` · function · ×1 files · ×1 uses

```ts
export async function runProof(id: string, stop: AbortSignal): Promise<EndedProof | null>
```

Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end, which it
answers. One stopped by `stop` records no end and answers null: the proof reads as interrupted.

**`syncDependents`** · `packages/agent-factory/src/central/central.ts:185` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-syncDependents)

**`syncDependents`** · `packages/agent-factory/src/central/sync.ts:218-227` · function · ×1 files · ×1 uses

```ts
export async function syncDependents(repo: string, target: string, env: RunnerEnv, run: SyncRun): Promise<void>
```

Offers what lands on `target` its green tip, then what lands on those whatever tip that leaves, recursively.
- One run per start branch at a time: a held lock is waited for, never skipped. A wave's runner of an older release
  holds it for a run that reaches no workspace and may have read the tip before this move
- A branch that fails is logged and holds back no other; a failure before any is reached is thrown

**`syncWorktree`** · `packages/agent-factory/src/central/central.ts:188` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](central/sync.ts.md#interface-syncWorktree)

**`syncWorktree`** · `packages/agent-factory/src/central/sync.ts:158-177` · function · ×1 files · ×1 uses

```ts
export async function syncWorktree(exec: Exec, root: string, { branch, mainBranch }: Pick<Task, "branch" | "mainBranch">, commit: string): Promise<WorktreeSync | null>
```

Merges `commit` into the worktree `root`; null when HEAD holds it already, conflicts with it or a git operation is in
progress. A merge, never a rebase: the branch's base becomes the synced commit, so its squash stays its own work.
- HEAD becomes a merge commit built without the worktree. A commit never holds markers: when HEAD itself conflicts
  with `commit`, nothing is synced
- The working tree gets `commit` merged into its snapshot (tracked and untracked files; ignored ones untouched):
  uncommitted work is kept, a file both sides changed holds conflict markers. The index is HEAD's afterwards
- All or nothing: a failing step puts back the snapshot and the HEAD before

**`targetGate`** · `packages/agent-factory/src/central/central.ts:173` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](central/proof.ts.md#interface-targetGate)

**`targetGate`** · `packages/agent-factory/src/central/proof.ts:288-293` · function · ×1 files · ×1 uses

```ts
export async function targetGate(repo: string, target: string, commit: string, fallbackOrigin: string | null, env: RunnerEnv, landed: Partial<LandedCommits> = {}): Promise<TargetGate>
```

Whether `commit` of `target` may be merged into the branches below it. One that no landing produced is proven
(`proveCentral`) with `fallbackOrigin` told of its end: every commit the factory authored is green already, so the
author of an unproven commit is outside it.
