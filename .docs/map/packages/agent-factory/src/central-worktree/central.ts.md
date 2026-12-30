# `packages/agent-factory/src/central-worktree/central.ts`

Defines what a central branch is and how the kinds that use one (plan, wave, chat workspace) differ.

A central branch is the branch on which a plan, a wave or a workspace collects its work. This file is the entry of that concept for the rest of the factory and passes on the steps implemented beside it.

Consumes:
- The sibling modules that fork, sync, prove and land central branches

Provides:
- One table of the rules per kind, among them which worktree a fork gets, what a clean-up does with uncommitted work and what of the branch the target gets
- The rules of a wave of a plan, which differ from a wave without one in landing as a merge commit instead of with a clean history

Facts:
- A chat workspace's worktree is a pinned pi-slot, since its agent needs installed packages; a plan's is a worktree outside the pool; a wave has none
- The rules by kind do not tell a plan's wave apart: whoever builds a wave's central branch picks the plan-wave rules when the wave has a plan

## Directory

- [`packages/agent-factory/src/central-worktree/`](../central-worktree.md)

## Imports

- [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/central-worktree/central-test-kit.ts`](central-test-kit.ts.md)
- [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-fix-waves.ts`](../plan/plan-fix-waves.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/gates-prove-runner.ts`](../wave/gates-prove-runner.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](../wave/wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](../wave/wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](../wave/wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CentralBranch`](#interface-CentralBranch) | interface | ×12 | ×59 | One central branch, whatever its kind. | `packages/agent-factory/src/central-worktree/central.ts:28-41` |
| [`targetMoved`](sync.ts.md#interface-targetMoved) | re-export | ×9 | ×10 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:221` |
| [`ProofView`](proof.ts.md#interface-ProofView) | re-export | ×7 | ×10 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:207` |
| [`SyncConflict`](#interface-SyncConflict) | type | ×7 | ×14 |  | `packages/agent-factory/src/central-worktree/central.ts:53-60` |
| [`proofView`](proof.ts.md#interface-proofView) | re-export | ×6 | ×7 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:197` |
| [`tipOf`](sync.ts.md#interface-tipOf) | re-export | ×6 | ×13 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:222` |
| [`LandedCommits`](proof.ts.md#interface-LandedCommits) | re-export | ×5 | ×6 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:205` |
| [`RULES`](#interface-RULES) | constant | ×5 | ×7 | The rules by kind; a wave of a plan has `PLAN_WAVE_RULES` instead. | `packages/agent-factory/src/central-worktree/central.ts:140-168` |
| [`SyncHooks`](sync.ts.md#interface-SyncHooks) | re-export | ×4 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:224` |
| [`SyncRecords`](sync.ts.md#interface-SyncRecords) | re-export | ×4 | ×7 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:225` |
| [`cleanUpCentral`](fork.ts.md#interface-cleanUpCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`proveCentral`](proof.ts.md#interface-proveCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:199` |
| [`syncCentral`](sync.ts.md#interface-syncCentral) | re-export | ×4 | ×7 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:216` |
| [`CentralSync`](#interface-CentralSync) | interface | ×3 | ×9 |  | `packages/agent-factory/src/central-worktree/central.ts:172-183` |
| [`affectedFiles`](sync.ts.md#interface-affectedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:210` |
| [`changedFiles`](sync.ts.md#interface-changedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:211` |
| [`followLanding`](land.ts.md#interface-followLanding) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`forkCentral`](fork.ts.md#interface-forkCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`landCentral`](land.ts.md#interface-landCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`proofRests`](proof.ts.md#interface-proofRests) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:193` |
| [`proofsDir`](proof.ts.md#interface-proofsDir) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:194` |
| [`syncMessage`](sync.ts.md#interface-syncMessage) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:218` |
| [`syncMoveError`](sync.ts.md#interface-syncMoveError) | re-export | ×3 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:219` |
| [`CentralSource`](#interface-CentralSource) | interface | ×2 | ×3 | Another branch whose code a central branch builds on. | `packages/agent-factory/src/central-worktree/central.ts:44-51` |
| [`isPublished`](land.ts.md#interface-isPublished) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`ownChangeBase`](sync.ts.md#interface-ownChangeBase) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:214` |
| [`proofKind`](proof.ts.md#interface-proofKind) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:191` |
| [`proofNeedsAttention`](proof.ts.md#interface-proofNeedsAttention) | re-export | ×2 | ×3 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:192` |
| [`removeLeftover`](fork.ts.md#interface-removeLeftover) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`touchedFiles`](sync.ts.md#interface-touchedFiles) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:223` |
| [`CentralKind`](#interface-CentralKind) | type | ×1 | ×4 |  | `packages/agent-factory/src/central-worktree/central.ts:25` |
| [`EndedProof`](proof.ts.md#interface-EndedProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:204` |
| [`LandingTargets`](#interface-LandingTargets) | type | ×1 | ×1 | The targets a step of a landing is done on: every one, or only the repository's default branch. | `packages/agent-factory/src/central-worktree/central.ts:63` |
| [`PLAN_WAVE_RULES`](#interface-PLAN_WAVE_RULES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/central-worktree/central.ts:170` |
| [`commitConflicts`](sync.ts.md#interface-commitConflicts) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:212` |
| [`detachOrphanedBranch`](fork.ts.md#interface-detachOrphanedBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`failingProof`](proof.ts.md#interface-failingProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:189` |
| [`findProof`](proof.ts.md#interface-findProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:190` |
| [`isHeldByTarget`](fork.ts.md#interface-isHeldByTarget) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`markedFiles`](sync.ts.md#interface-markedFiles) | re-export | ×1 | ×2 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:213` |
| [`ownChangeBaseSince`](sync.ts.md#interface-ownChangeBaseSince) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:215` |
| [`proofsOf`](proof.ts.md#interface-proofsOf) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:195` |
| [`proofsOfCommit`](proof.ts.md#interface-proofsOfCommit) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:196` |
| [`proveBranch`](proof.ts.md#interface-proveBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:198` |
| [`publishLanding`](land.ts.md#interface-publishLanding) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`recordedTargetGate`](proof.ts.md#interface-recordedTargetGate) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:202` |
| [`redProof`](proof.ts.md#interface-redProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:200` |
| [`runProof`](proof.ts.md#interface-runProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:201` |
| [`syncDependents`](sync.ts.md#interface-syncDependents) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:217` |
| [`syncWorktree`](sync.ts.md#interface-syncWorktree) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:220` |
| [`targetGate`](proof.ts.md#interface-targetGate) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:203` |
| [`CentralRules`](#interface-CentralRules) | interface | ×0 | ×0 | Every point in which the shared code treats the kinds differently, each with its reason. What they share is tested once… | `packages/agent-factory/src/central-worktree/central.ts:69-137` |
| [`ProofState`](proof.ts.md#interface-ProofState) | re-export | ×0 | ×0 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:206` |
| [`SyncRun`](sync.ts.md#interface-SyncRun) | re-export | ×0 | ×0 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:226` |
| [`failingLogPath`](proof.ts.md#interface-failingLogPath) | re-export | ×0 | ×0 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:188` |

<a id="interface-CentralBranch"></a>

**`CentralBranch`** · `packages/agent-factory/src/central-worktree/central.ts:28-41` · interface · ×12 files · ×59 uses

```ts
export interface CentralBranch
```

One central branch, whatever its kind.

<a id="interface-targetMoved"></a>

**`targetMoved`** · `packages/agent-factory/src/central-worktree/central.ts:221` · re-export · ×9 files · ×10 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-targetMoved)

<a id="interface-ProofView"></a>

**`ProofView`** · `packages/agent-factory/src/central-worktree/central.ts:207` · re-export · ×7 files · ×10 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-ProofView)

<a id="interface-SyncConflict"></a>

**`SyncConflict`** · `packages/agent-factory/src/central-worktree/central.ts:53-60` · type · ×7 files · ×14 uses

```ts
export type SyncConflict
```

<a id="interface-proofView"></a>

**`proofView`** · `packages/agent-factory/src/central-worktree/central.ts:197` · re-export · ×6 files · ×7 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proofView)

<a id="interface-tipOf"></a>

**`tipOf`** · `packages/agent-factory/src/central-worktree/central.ts:222` · re-export · ×6 files · ×13 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-tipOf)

<a id="interface-LandedCommits"></a>

**`LandedCommits`** · `packages/agent-factory/src/central-worktree/central.ts:205` · re-export · ×5 files · ×6 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-LandedCommits)

<a id="interface-RULES"></a>

**`RULES`** · `packages/agent-factory/src/central-worktree/central.ts:140-168` · constant · ×5 files · ×7 uses

```ts
export const RULES: Record<CentralKind, CentralRules>
```

The rules by kind; a wave of a plan has `PLAN_WAVE_RULES` instead.

<a id="interface-SyncHooks"></a>

**`SyncHooks`** · `packages/agent-factory/src/central-worktree/central.ts:224` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-SyncHooks)

<a id="interface-SyncRecords"></a>

**`SyncRecords`** · `packages/agent-factory/src/central-worktree/central.ts:225` · re-export · ×4 files · ×7 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-SyncRecords)

<a id="interface-cleanUpCentral"></a>

**`cleanUpCentral`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md#interface-cleanUpCentral)

<a id="interface-proveCentral"></a>

**`proveCentral`** · `packages/agent-factory/src/central-worktree/central.ts:199` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proveCentral)

<a id="interface-syncCentral"></a>

**`syncCentral`** · `packages/agent-factory/src/central-worktree/central.ts:216` · re-export · ×4 files · ×7 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-syncCentral)

<a id="interface-CentralSync"></a>

**`CentralSync`** · `packages/agent-factory/src/central-worktree/central.ts:172-183` · interface · ×3 files · ×9 uses

```ts
export interface CentralSync
```

<a id="interface-affectedFiles"></a>

**`affectedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:210` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-affectedFiles)

<a id="interface-changedFiles"></a>

**`changedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:211` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-changedFiles)

<a id="interface-followLanding"></a>

**`followLanding`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md#interface-followLanding)

<a id="interface-forkCentral"></a>

**`forkCentral`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md#interface-forkCentral)

<a id="interface-landCentral"></a>

**`landCentral`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md#interface-landCentral)

<a id="interface-proofRests"></a>

**`proofRests`** · `packages/agent-factory/src/central-worktree/central.ts:193` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proofRests)

<a id="interface-proofsDir"></a>

**`proofsDir`** · `packages/agent-factory/src/central-worktree/central.ts:194` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proofsDir)

<a id="interface-syncMessage"></a>

**`syncMessage`** · `packages/agent-factory/src/central-worktree/central.ts:218` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-syncMessage)

<a id="interface-syncMoveError"></a>

**`syncMoveError`** · `packages/agent-factory/src/central-worktree/central.ts:219` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-syncMoveError)

<a id="interface-CentralSource"></a>

**`CentralSource`** · `packages/agent-factory/src/central-worktree/central.ts:44-51` · interface · ×2 files · ×3 uses

```ts
export interface CentralSource
```

Another branch whose code a central branch builds on.

<a id="interface-isPublished"></a>

**`isPublished`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md#interface-isPublished)

<a id="interface-ownChangeBase"></a>

**`ownChangeBase`** · `packages/agent-factory/src/central-worktree/central.ts:214` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-ownChangeBase)

<a id="interface-proofKind"></a>

**`proofKind`** · `packages/agent-factory/src/central-worktree/central.ts:191` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proofKind)

<a id="interface-proofNeedsAttention"></a>

**`proofNeedsAttention`** · `packages/agent-factory/src/central-worktree/central.ts:192` · re-export · ×2 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proofNeedsAttention)

<a id="interface-removeLeftover"></a>

**`removeLeftover`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md#interface-removeLeftover)

<a id="interface-touchedFiles"></a>

**`touchedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:223` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-touchedFiles)

<a id="interface-CentralKind"></a>

**`CentralKind`** · `packages/agent-factory/src/central-worktree/central.ts:25` · type · ×1 files · ×4 uses

```ts
export type CentralKind
```

<a id="interface-EndedProof"></a>

**`EndedProof`** · `packages/agent-factory/src/central-worktree/central.ts:204` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-EndedProof)

<a id="interface-LandingTargets"></a>

**`LandingTargets`** · `packages/agent-factory/src/central-worktree/central.ts:63` · type · ×1 files · ×1 uses

```ts
export type LandingTargets
```

The targets a step of a landing is done on: every one, or only the repository's default branch.

<a id="interface-PLAN_WAVE_RULES"></a>

**`PLAN_WAVE_RULES`** · `packages/agent-factory/src/central-worktree/central.ts:170` · constant · ×1 files · ×1 uses

```ts
export const PLAN_WAVE_RULES: CentralRules
```

<a id="interface-commitConflicts"></a>

**`commitConflicts`** · `packages/agent-factory/src/central-worktree/central.ts:212` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-commitConflicts)

<a id="interface-detachOrphanedBranch"></a>

**`detachOrphanedBranch`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md#interface-detachOrphanedBranch)

<a id="interface-failingProof"></a>

**`failingProof`** · `packages/agent-factory/src/central-worktree/central.ts:189` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-failingProof)

<a id="interface-findProof"></a>

**`findProof`** · `packages/agent-factory/src/central-worktree/central.ts:190` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-findProof)

<a id="interface-isHeldByTarget"></a>

**`isHeldByTarget`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](fork.ts.md#interface-isHeldByTarget)

<a id="interface-markedFiles"></a>

**`markedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:213` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-markedFiles)

<a id="interface-ownChangeBaseSince"></a>

**`ownChangeBaseSince`** · `packages/agent-factory/src/central-worktree/central.ts:215` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-ownChangeBaseSince)

<a id="interface-proofsOf"></a>

**`proofsOf`** · `packages/agent-factory/src/central-worktree/central.ts:195` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proofsOf)

<a id="interface-proofsOfCommit"></a>

**`proofsOfCommit`** · `packages/agent-factory/src/central-worktree/central.ts:196` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proofsOfCommit)

<a id="interface-proveBranch"></a>

**`proveBranch`** · `packages/agent-factory/src/central-worktree/central.ts:198` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-proveBranch)

<a id="interface-publishLanding"></a>

**`publishLanding`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](land.ts.md#interface-publishLanding)

<a id="interface-recordedTargetGate"></a>

**`recordedTargetGate`** · `packages/agent-factory/src/central-worktree/central.ts:202` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-recordedTargetGate)

<a id="interface-redProof"></a>

**`redProof`** · `packages/agent-factory/src/central-worktree/central.ts:200` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-redProof)

<a id="interface-runProof"></a>

**`runProof`** · `packages/agent-factory/src/central-worktree/central.ts:201` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-runProof)

<a id="interface-syncDependents"></a>

**`syncDependents`** · `packages/agent-factory/src/central-worktree/central.ts:217` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-syncDependents)

<a id="interface-syncWorktree"></a>

**`syncWorktree`** · `packages/agent-factory/src/central-worktree/central.ts:220` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-syncWorktree)

<a id="interface-targetGate"></a>

**`targetGate`** · `packages/agent-factory/src/central-worktree/central.ts:203` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-targetGate)

<a id="interface-CentralRules"></a>

**`CentralRules`** · `packages/agent-factory/src/central-worktree/central.ts:69-137` · interface · ×0 files · ×0 uses

```ts
export interface CentralRules
```

Every point in which the shared code treats the kinds differently, each with its reason. What they share is tested once
per kind in `kinds.test.ts`.

<a id="interface-ProofState"></a>

**`ProofState`** · `packages/agent-factory/src/central-worktree/central.ts:206` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-ProofState)

<a id="interface-SyncRun"></a>

**`SyncRun`** · `packages/agent-factory/src/central-worktree/central.ts:226` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](sync.ts.md#interface-SyncRun)

<a id="interface-failingLogPath"></a>

**`failingLogPath`** · `packages/agent-factory/src/central-worktree/central.ts:188` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](proof.ts.md#interface-failingLogPath)
