# `packages/agent-factory/src/central/central.ts`

Central branches (contract central-branch): the one home of the concept, its terms and the rules its kinds differ in.

## Directory

- [`packages/agent-factory/src/central/`](../central.md)

## Imports

- [`packages/agent-factory/src/central/fork.ts`](fork.ts.md)
- [`packages/agent-factory/src/central/land.ts`](land.ts.md)
- [`packages/agent-factory/src/central/proof.ts`](proof.ts.md)
- [`packages/agent-factory/src/central/sync.ts`](sync.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/central/central-test-kit.ts`](central-test-kit.ts.md)
- [`packages/agent-factory/src/central/fork.ts`](fork.ts.md)
- [`packages/agent-factory/src/central/land.ts`](land.ts.md)
- [`packages/agent-factory/src/central/sync.ts`](sync.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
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
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](../wave/wave-proof-gate.ts.md)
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
| [`CentralBranch`](#interface-CentralBranch) | interface | ×8 | ×43 | One central branch, whatever its kind. | `packages/agent-factory/src/central/central.ts:28-39` |
| [`targetMoved`](sync.ts.md#interface-targetMoved) | re-export | ×8 | ×8 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:189` |
| [`ProofView`](proof.ts.md#interface-ProofView) | re-export | ×6 | ×9 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:177` |
| [`proofView`](proof.ts.md#interface-proofView) | re-export | ×6 | ×7 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:168` |
| [`RULES`](#interface-RULES) | constant | ×5 | ×7 |  | `packages/agent-factory/src/central/central.ts:113-141` |
| [`LandedCommits`](proof.ts.md#interface-LandedCommits) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:175` |
| [`SyncHooks`](sync.ts.md#interface-SyncHooks) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:192` |
| [`SyncRecords`](sync.ts.md#interface-SyncRecords) | re-export | ×4 | ×7 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:193` |
| [`cleanUpCentral`](fork.ts.md#interface-cleanUpCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`proveCentral`](proof.ts.md#interface-proveCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:170` |
| [`syncCentral`](sync.ts.md#interface-syncCentral) | re-export | ×4 | ×5 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:184` |
| [`tipOf`](sync.ts.md#interface-tipOf) | re-export | ×4 | ×9 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:190` |
| [`CentralSync`](#interface-CentralSync) | interface | ×3 | ×7 |  | `packages/agent-factory/src/central/central.ts:143-154` |
| [`affectedFiles`](sync.ts.md#interface-affectedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:180` |
| [`changedFiles`](sync.ts.md#interface-changedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:181` |
| [`followLanding`](land.ts.md#interface-followLanding) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`forkCentral`](fork.ts.md#interface-forkCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`landCentral`](land.ts.md#interface-landCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`proofRests`](proof.ts.md#interface-proofRests) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:164` |
| [`syncMessage`](sync.ts.md#interface-syncMessage) | re-export | ×3 | ×3 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:186` |
| [`isPublished`](land.ts.md#interface-isPublished) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`proofKind`](proof.ts.md#interface-proofKind) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:162` |
| [`proofNeedsAttention`](proof.ts.md#interface-proofNeedsAttention) | re-export | ×2 | ×3 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:163` |
| [`removeLeftover`](fork.ts.md#interface-removeLeftover) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`syncMoveError`](sync.ts.md#interface-syncMoveError) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:187` |
| [`touchedFiles`](sync.ts.md#interface-touchedFiles) | re-export | ×2 | ×2 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:191` |
| [`CentralKind`](#interface-CentralKind) | type | ×1 | ×4 |  | `packages/agent-factory/src/central/central.ts:25` |
| [`EndedProof`](proof.ts.md#interface-EndedProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:174` |
| [`LandingTargets`](#interface-LandingTargets) | type | ×1 | ×1 | The targets a step of a landing is done on: every one, or only the repository's default branch. | `packages/agent-factory/src/central/central.ts:42` |
| [`commitConflicts`](sync.ts.md#interface-commitConflicts) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:182` |
| [`detachOrphanedBranch`](fork.ts.md#interface-detachOrphanedBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`failingProof`](proof.ts.md#interface-failingProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:160` |
| [`findProof`](proof.ts.md#interface-findProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:161` |
| [`isHeldByTarget`](fork.ts.md#interface-isHeldByTarget) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/fork.ts | `packages/agent-factory/src/central/central.ts:156` |
| [`markedFiles`](sync.ts.md#interface-markedFiles) | re-export | ×1 | ×2 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:183` |
| [`proofsDir`](proof.ts.md#interface-proofsDir) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:165` |
| [`proofsOf`](proof.ts.md#interface-proofsOf) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:166` |
| [`proofsOfCommit`](proof.ts.md#interface-proofsOfCommit) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:167` |
| [`proveBranch`](proof.ts.md#interface-proveBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:169` |
| [`publishLanding`](land.ts.md#interface-publishLanding) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/land.ts | `packages/agent-factory/src/central/central.ts:157` |
| [`redProof`](proof.ts.md#interface-redProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:171` |
| [`runProof`](proof.ts.md#interface-runProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:172` |
| [`syncDependents`](sync.ts.md#interface-syncDependents) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:185` |
| [`syncWorktree`](sync.ts.md#interface-syncWorktree) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:188` |
| [`targetGate`](proof.ts.md#interface-targetGate) | re-export | ×1 | ×1 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:173` |
| [`CentralRules`](#interface-CentralRules) | interface | ×0 | ×0 | Every point in which the shared code treats the kinds differently, each with its reason. What they share is tested once… | `packages/agent-factory/src/central/central.ts:48-111` |
| [`ProofState`](proof.ts.md#interface-ProofState) | re-export | ×0 | ×0 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:176` |
| [`SyncRun`](sync.ts.md#interface-SyncRun) | re-export | ×0 | ×0 | from packages/agent-factory/src/central/sync.ts | `packages/agent-factory/src/central/central.ts:194` |
| [`failingLogPath`](proof.ts.md#interface-failingLogPath) | re-export | ×0 | ×0 | from packages/agent-factory/src/central/proof.ts | `packages/agent-factory/src/central/central.ts:159` |

<a id="interface-CentralBranch"></a>

**`CentralBranch`** · `packages/agent-factory/src/central/central.ts:28-39` · interface · ×8 files · ×43 uses

```ts
export interface CentralBranch
```

One central branch, whatever its kind.

<a id="interface-targetMoved"></a>

**`targetMoved`** · `packages/agent-factory/src/central/central.ts:189` · re-export · ×8 files · ×8 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-targetMoved)

<a id="interface-ProofView"></a>

**`ProofView`** · `packages/agent-factory/src/central/central.ts:177` · re-export · ×6 files · ×9 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-ProofView)

<a id="interface-proofView"></a>

**`proofView`** · `packages/agent-factory/src/central/central.ts:168` · re-export · ×6 files · ×7 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proofView)

<a id="interface-RULES"></a>

**`RULES`** · `packages/agent-factory/src/central/central.ts:113-141` · constant · ×5 files · ×7 uses

```ts
export const RULES: Record<CentralKind, CentralRules>
```

<a id="interface-LandedCommits"></a>

**`LandedCommits`** · `packages/agent-factory/src/central/central.ts:175` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-LandedCommits)

<a id="interface-SyncHooks"></a>

**`SyncHooks`** · `packages/agent-factory/src/central/central.ts:192` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-SyncHooks)

<a id="interface-SyncRecords"></a>

**`SyncRecords`** · `packages/agent-factory/src/central/central.ts:193` · re-export · ×4 files · ×7 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-SyncRecords)

<a id="interface-cleanUpCentral"></a>

**`cleanUpCentral`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](fork.ts.md#interface-cleanUpCentral)

<a id="interface-proveCentral"></a>

**`proveCentral`** · `packages/agent-factory/src/central/central.ts:170` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proveCentral)

<a id="interface-syncCentral"></a>

**`syncCentral`** · `packages/agent-factory/src/central/central.ts:184` · re-export · ×4 files · ×5 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-syncCentral)

<a id="interface-tipOf"></a>

**`tipOf`** · `packages/agent-factory/src/central/central.ts:190` · re-export · ×4 files · ×9 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-tipOf)

<a id="interface-CentralSync"></a>

**`CentralSync`** · `packages/agent-factory/src/central/central.ts:143-154` · interface · ×3 files · ×7 uses

```ts
export interface CentralSync
```

<a id="interface-affectedFiles"></a>

**`affectedFiles`** · `packages/agent-factory/src/central/central.ts:180` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-affectedFiles)

<a id="interface-changedFiles"></a>

**`changedFiles`** · `packages/agent-factory/src/central/central.ts:181` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-changedFiles)

<a id="interface-followLanding"></a>

**`followLanding`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/land.ts`](land.ts.md#interface-followLanding)

<a id="interface-forkCentral"></a>

**`forkCentral`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](fork.ts.md#interface-forkCentral)

<a id="interface-landCentral"></a>

**`landCentral`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/land.ts`](land.ts.md#interface-landCentral)

<a id="interface-proofRests"></a>

**`proofRests`** · `packages/agent-factory/src/central/central.ts:164` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proofRests)

<a id="interface-syncMessage"></a>

**`syncMessage`** · `packages/agent-factory/src/central/central.ts:186` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-syncMessage)

<a id="interface-isPublished"></a>

**`isPublished`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/land.ts`](land.ts.md#interface-isPublished)

<a id="interface-proofKind"></a>

**`proofKind`** · `packages/agent-factory/src/central/central.ts:162` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proofKind)

<a id="interface-proofNeedsAttention"></a>

**`proofNeedsAttention`** · `packages/agent-factory/src/central/central.ts:163` · re-export · ×2 files · ×3 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proofNeedsAttention)

<a id="interface-removeLeftover"></a>

**`removeLeftover`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](fork.ts.md#interface-removeLeftover)

<a id="interface-syncMoveError"></a>

**`syncMoveError`** · `packages/agent-factory/src/central/central.ts:187` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-syncMoveError)

<a id="interface-touchedFiles"></a>

**`touchedFiles`** · `packages/agent-factory/src/central/central.ts:191` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-touchedFiles)

<a id="interface-CentralKind"></a>

**`CentralKind`** · `packages/agent-factory/src/central/central.ts:25` · type · ×1 files · ×4 uses

```ts
export type CentralKind
```

<a id="interface-EndedProof"></a>

**`EndedProof`** · `packages/agent-factory/src/central/central.ts:174` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-EndedProof)

<a id="interface-LandingTargets"></a>

**`LandingTargets`** · `packages/agent-factory/src/central/central.ts:42` · type · ×1 files · ×1 uses

```ts
export type LandingTargets
```

The targets a step of a landing is done on: every one, or only the repository's default branch.

<a id="interface-commitConflicts"></a>

**`commitConflicts`** · `packages/agent-factory/src/central/central.ts:182` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-commitConflicts)

<a id="interface-detachOrphanedBranch"></a>

**`detachOrphanedBranch`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](fork.ts.md#interface-detachOrphanedBranch)

<a id="interface-failingProof"></a>

**`failingProof`** · `packages/agent-factory/src/central/central.ts:160` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-failingProof)

<a id="interface-findProof"></a>

**`findProof`** · `packages/agent-factory/src/central/central.ts:161` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-findProof)

<a id="interface-isHeldByTarget"></a>

**`isHeldByTarget`** · `packages/agent-factory/src/central/central.ts:156` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/fork.ts`](fork.ts.md#interface-isHeldByTarget)

<a id="interface-markedFiles"></a>

**`markedFiles`** · `packages/agent-factory/src/central/central.ts:183` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-markedFiles)

<a id="interface-proofsDir"></a>

**`proofsDir`** · `packages/agent-factory/src/central/central.ts:165` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proofsDir)

<a id="interface-proofsOf"></a>

**`proofsOf`** · `packages/agent-factory/src/central/central.ts:166` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proofsOf)

<a id="interface-proofsOfCommit"></a>

**`proofsOfCommit`** · `packages/agent-factory/src/central/central.ts:167` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proofsOfCommit)

<a id="interface-proveBranch"></a>

**`proveBranch`** · `packages/agent-factory/src/central/central.ts:169` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-proveBranch)

<a id="interface-publishLanding"></a>

**`publishLanding`** · `packages/agent-factory/src/central/central.ts:157` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/land.ts`](land.ts.md#interface-publishLanding)

<a id="interface-redProof"></a>

**`redProof`** · `packages/agent-factory/src/central/central.ts:171` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-redProof)

<a id="interface-runProof"></a>

**`runProof`** · `packages/agent-factory/src/central/central.ts:172` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-runProof)

<a id="interface-syncDependents"></a>

**`syncDependents`** · `packages/agent-factory/src/central/central.ts:185` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-syncDependents)

<a id="interface-syncWorktree"></a>

**`syncWorktree`** · `packages/agent-factory/src/central/central.ts:188` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-syncWorktree)

<a id="interface-targetGate"></a>

**`targetGate`** · `packages/agent-factory/src/central/central.ts:173` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-targetGate)

<a id="interface-CentralRules"></a>

**`CentralRules`** · `packages/agent-factory/src/central/central.ts:48-111` · interface · ×0 files · ×0 uses

```ts
export interface CentralRules
```

Every point in which the shared code treats the kinds differently, each with its reason. What they share is tested once
per kind in `kinds.test.ts`.

<a id="interface-ProofState"></a>

**`ProofState`** · `packages/agent-factory/src/central/central.ts:176` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-ProofState)

<a id="interface-SyncRun"></a>

**`SyncRun`** · `packages/agent-factory/src/central/central.ts:194` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/central/sync.ts`](sync.ts.md#interface-SyncRun)

<a id="interface-failingLogPath"></a>

**`failingLogPath`** · `packages/agent-factory/src/central/central.ts:159` · re-export · ×0 files · ×0 uses

Defined in [`packages/agent-factory/src/central/proof.ts`](proof.ts.md#interface-failingLogPath)
