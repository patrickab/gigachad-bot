# `packages/agent-factory/src/central-worktree`

Manages the branches where plans, waves and workspaces collect work: creates, updates, tests and lands them.

A central branch is the branch on which a plan, a wave (a batch of tasks) or a workspace (the long-lived folder of an agent outside the factory) collects its work. The three kinds share one implementation of its life, and rules in `central.ts` say how they differ, for example which worktree a new branch gets, what a clean-up does with uncommitted work and what of the branch the target gets when it lands: a plan or a wave without one lands with a clean history that leaves out its own commits, a plan's wave as a merge commit that keeps them, a workspace as one new commit.

`fork.ts` creates the branch with the checkout its kind prescribes and later cleans it up, keeping a branch whose commits the target (the branch it lands on) lacks, except a landed one of a kind without a checkout. `sync.ts` merges the target and the other branches it builds on into it. `proof.ts` runs the repository's merge gates (its checks) on a commit of a branch or target, as a detached job. `land.ts` lands the branch on its target and, for the kinds and cases that publish, pushes it and runs the after-landing hook. A failed fork leaves neither branch nor checkout behind, or its error names what could not be removed.

## Boundaries

- `central.ts` is the entry for the rest of the factory and passes on the steps implemented beside it (`central.ts`)
- What only the records of waves and plans tell of commits is handed in by the caller (`sync.ts`, `proof.ts`)
- Fork and clean-up take no lock: the caller holds its record's lock or claim around them (`fork.ts`)

## Where to change

- Change how plan, wave and workspace branches differ in worktree, clean-up, landing form or publishing: `packages/agent-factory/src/central-worktree/central.ts`
- Change which checks must pass on a branch or target before its code is merged further: `packages/agent-factory/src/central-worktree/proof.ts`
- Change what an agent is told when changes merged into its branch affect its files: `packages/agent-factory/src/central-worktree/sync.ts`
- Change the push or hooks that follow a landing: `packages/agent-factory/src/central-worktree/land.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                             | Description |
| ---------------------------------------------------------------- | --- |
| [`central-test-kit.ts`](central-worktree/central-test-kit.ts.md) | Test kit that sets up central branches of all three kinds, recorded proofs and checkouts in a temporary repository. |
| [`central.ts`](central-worktree/central.ts.md)                   | Defines what a central branch is and how the kinds that use one (plan, wave, chat workspace) differ. |
| [`fork.ts`](central-worktree/fork.ts.md)                         | Creates and cleans up a central branch with its worktree, as plans, waves and workspaces need it. |
| [`land.ts`](central-worktree/land.ts.md)                         | Lands a central branch on its target, then pushes it, starts the after-land hook and updates dependent branches. |
| [`proof.ts`](central-worktree/proof.ts.md)                       | Runs a repository's merge gates on a branch tip in the background and records whether that commit is green or red. |
| [`sync.ts`](central-worktree/sync.ts.md)                         | Keeps central branches up to date with their target and source branches by plain git merges, without a model. |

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
| [`targetMoved`](central-worktree/sync.ts.md#interface-targetMoved) | re-export | ×9 | ×10 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:221` |
| [`targetMoved`](central-worktree/sync.ts.md#interface-targetMoved) | function | ×9 | ×10 | Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.… | `packages/agent-factory/src/central-worktree/sync.ts:507-519` |
| [`CentralBranch`](central-worktree/central.ts.md#interface-CentralBranch) | interface | ×8 | ×14 | One central branch, whatever its kind. | `packages/agent-factory/src/central-worktree/central.ts:28-41` |
| [`ProofView`](central-worktree/proof.ts.md#interface-ProofView) | re-export | ×7 | ×10 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:207` |
| [`ProofView`](central-worktree/proof.ts.md#interface-ProofView) | interface | ×7 | ×10 |  | `packages/agent-factory/src/central-worktree/proof.ts:66-76` |
| [`SyncConflict`](central-worktree/central.ts.md#interface-SyncConflict) | type | ×6 | ×10 |  | `packages/agent-factory/src/central-worktree/central.ts:53-60` |
| [`proofView`](central-worktree/proof.ts.md#interface-proofView) | re-export | ×6 | ×7 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:197` |
| [`proofView`](central-worktree/proof.ts.md#interface-proofView) | function | ×6 | ×7 |  | `packages/agent-factory/src/central-worktree/proof.ts:145-147` |
| [`tipOf`](central-worktree/sync.ts.md#interface-tipOf) | re-export | ×6 | ×13 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:222` |
| [`tipOf`](central-worktree/sync.ts.md#interface-tipOf) | function | ×6 | ×13 | The commit `branch` of `repo` points at. | `packages/agent-factory/src/central-worktree/sync.ts:45-47` |
| [`LandedCommits`](central-worktree/proof.ts.md#interface-LandedCommits) | re-export | ×5 | ×6 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:205` |
| [`LandedCommits`](central-worktree/proof.ts.md#interface-LandedCommits) | interface | ×5 | ×6 | Which commits the factory's own landings produced, read from records of higher areas. | `packages/agent-factory/src/central-worktree/proof.ts:79-84` |
| [`RULES`](central-worktree/central.ts.md#interface-RULES) | constant | ×4 | ×6 | The rules by kind; a wave of a plan has `PLAN_WAVE_RULES` instead. | `packages/agent-factory/src/central-worktree/central.ts:140-168` |
| [`SyncHooks`](central-worktree/sync.ts.md#interface-SyncHooks) | re-export | ×4 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:224` |
| [`SyncHooks`](central-worktree/sync.ts.md#interface-SyncHooks) | interface | ×4 | ×4 | What a kind hands in for its central branches. | `packages/agent-factory/src/central-worktree/sync.ts:349-366` |
| [`SyncRecords`](central-worktree/sync.ts.md#interface-SyncRecords) | re-export | ×4 | ×7 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:225` |
| [`SyncRecords`](central-worktree/sync.ts.md#interface-SyncRecords) | interface | ×4 | ×7 | What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in. | `packages/agent-factory/src/central-worktree/sync.ts:524-530` |
| [`cleanUpCentral`](central-worktree/fork.ts.md#interface-cleanUpCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`cleanUpCentral`](central-worktree/fork.ts.md#interface-cleanUpCentral) | function | ×4 | ×4 | Frees the central worktree and deletes the branch, unless the target lacks commits of it (`isBranchKept`). | `packages/agent-factory/src/central-worktree/fork.ts:120-139` |
| [`proveCentral`](central-worktree/proof.ts.md#interface-proveCentral) | re-export | ×4 | ×4 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:199` |
| [`proveCentral`](central-worktree/proof.ts.md#interface-proveCentral) | function | ×4 | ×4 | The id of the proof of `branch`'s tip `commit`; null when it is green without one (`needsProof`). | `packages/agent-factory/src/central-worktree/proof.ts:237-247` |
| [`syncCentral`](central-worktree/sync.ts.md#interface-syncCentral) | re-export | ×4 | ×7 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:216` |
| [`syncCentral`](central-worktree/sync.ts.md#interface-syncCentral) | function | ×4 | ×7 | Merges the target and the tip of every source into the central branch. | `packages/agent-factory/src/central-worktree/sync.ts:80-82` |
| [`affectedFiles`](central-worktree/sync.ts.md#interface-affectedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:210` |
| [`affectedFiles`](central-worktree/sync.ts.md#interface-affectedFiles) | function | ×3 | ×4 | The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file… | `packages/agent-factory/src/central-worktree/sync.ts:546-553` |
| [`changedFiles`](central-worktree/sync.ts.md#interface-changedFiles) | re-export | ×3 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:211` |
| [`changedFiles`](central-worktree/sync.ts.md#interface-changedFiles) | function | ×3 | ×4 | Files `from..to` changes, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:533-535` |
| [`followLanding`](central-worktree/land.ts.md#interface-followLanding) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`followLanding`](central-worktree/land.ts.md#interface-followLanding) | function | ×3 | ×3 | What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when… | `packages/agent-factory/src/central-worktree/land.ts:169-179` |
| [`forkCentral`](central-worktree/fork.ts.md#interface-forkCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`forkCentral`](central-worktree/fork.ts.md#interface-forkCentral) | function | ×3 | ×3 | Creates the branch at `base`, with its worktree, and runs `record` on it; answers what `record` does. | `packages/agent-factory/src/central-worktree/fork.ts:58-71` |
| [`landCentral`](central-worktree/land.ts.md#interface-landCentral) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`landCentral`](central-worktree/land.ts.md#interface-landCentral) | function | ×3 | ×3 | Lands `central` on its target. | `packages/agent-factory/src/central-worktree/land.ts:74-102` |
| [`proofRests`](central-worktree/proof.ts.md#interface-proofRests) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:193` |
| [`proofRests`](central-worktree/proof.ts.md#interface-proofRests) | function | ×3 | ×3 | It ends no more by itself: ended, or interrupted. | `packages/agent-factory/src/central-worktree/proof.ts:182-184` |
| [`syncMessage`](central-worktree/sync.ts.md#interface-syncMessage) | re-export | ×3 | ×3 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:218` |
| [`syncMessage`](central-worktree/sync.ts.md#interface-syncMessage) | function | ×3 | ×3 | The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged in… | `packages/agent-factory/src/central-worktree/sync.ts:571-583` |
| [`syncMoveError`](central-worktree/sync.ts.md#interface-syncMoveError) | re-export | ×3 | ×4 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:219` |
| [`syncMoveError`](central-worktree/sync.ts.md#interface-syncMoveError) | function | ×3 | ×4 |  | `packages/agent-factory/src/central-worktree/sync.ts:84-86` |
| [`CentralSource`](central-worktree/central.ts.md#interface-CentralSource) | interface | ×2 | ×3 | Another branch whose code a central branch builds on. | `packages/agent-factory/src/central-worktree/central.ts:44-51` |
| [`CentralSync`](central-worktree/central.ts.md#interface-CentralSync) | interface | ×2 | ×3 |  | `packages/agent-factory/src/central-worktree/central.ts:172-183` |
| [`isPublished`](central-worktree/land.ts.md#interface-isPublished) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`isPublished`](central-worktree/land.ts.md#interface-isPublished) | function | ×2 | ×2 | Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`). | `packages/agent-factory/src/central-worktree/land.ts:182-184` |
| [`ownChangeBase`](central-worktree/sync.ts.md#interface-ownChangeBase) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:214` |
| [`ownChangeBase`](central-worktree/sync.ts.md#interface-ownChangeBase) | function | ×2 | ×2 | A commit whose diff to the branch's tip is only what the branch itself changed: the latest commit of the target it… | `packages/agent-factory/src/central-worktree/sync.ts:230-236` |
| [`proofKind`](central-worktree/proof.ts.md#interface-proofKind) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:191` |
| [`proofKind`](central-worktree/proof.ts.md#interface-proofKind) | constant | ×2 | ×2 | A proof as a detached job. | `packages/agent-factory/src/central-worktree/proof.ts:135-143` |
| [`proofNeedsAttention`](central-worktree/proof.ts.md#interface-proofNeedsAttention) | re-export | ×2 | ×3 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:192` |
| [`proofNeedsAttention`](central-worktree/proof.ts.md#interface-proofNeedsAttention) | function | ×2 | ×3 | It waits for the supervisor: `failing` or interrupted. | `packages/agent-factory/src/central-worktree/proof.ts:187-189` |
| [`proofsDir`](central-worktree/proof.ts.md#interface-proofsDir) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:194` |
| [`proofsDir`](central-worktree/proof.ts.md#interface-proofsDir) | function | ×2 | ×2 |  | `packages/agent-factory/src/central-worktree/proof.ts:98-100` |
| [`removeLeftover`](central-worktree/fork.ts.md#interface-removeLeftover) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`removeLeftover`](central-worktree/fork.ts.md#interface-removeLeftover) | function | ×2 | ×2 | Cleans up what a cut-off fork left under the name of a new central branch; `refused` when it holds work its target… | `packages/agent-factory/src/central-worktree/fork.ts:149-153` |
| [`touchedFiles`](central-worktree/sync.ts.md#interface-touchedFiles) | re-export | ×2 | ×2 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:223` |
| [`touchedFiles`](central-worktree/sync.ts.md#interface-touchedFiles) | function | ×2 | ×2 | Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted. | `packages/agent-factory/src/central-worktree/sync.ts:538-540` |
| [`EndedProof`](central-worktree/proof.ts.md#interface-EndedProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:204` |
| [`EndedProof`](central-worktree/proof.ts.md#interface-EndedProof) | type | ×1 | ×1 | What `runProof` answers of the proof it ended. | `packages/agent-factory/src/central-worktree/proof.ts:130` |
| [`PLAN_WAVE_RULES`](central-worktree/central.ts.md#interface-PLAN_WAVE_RULES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/central-worktree/central.ts:170` |
| [`commitConflicts`](central-worktree/sync.ts.md#interface-commitConflicts) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:212` |
| [`commitConflicts`](central-worktree/sync.ts.md#interface-commitConflicts) | function | ×1 | ×1 | The files in which the commits of the worktree's HEAD conflict with `commit`, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:211-214` |
| [`detachOrphanedBranch`](central-worktree/fork.ts.md#interface-detachOrphanedBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`detachOrphanedBranch`](central-worktree/fork.ts.md#interface-detachOrphanedBranch) | function | ×1 | ×1 | Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave runner… | `packages/agent-factory/src/central-worktree/fork.ts:205-217` |
| [`failingProof`](central-worktree/proof.ts.md#interface-failingProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:189` |
| [`failingProof`](central-worktree/proof.ts.md#interface-failingProof) | function | ×1 | ×1 | The latest failing proof of `commit` in `repo`, if one ended. | `packages/agent-factory/src/central-worktree/proof.ts:281-283` |
| [`findProof`](central-worktree/proof.ts.md#interface-findProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:190` |
| [`findProof`](central-worktree/proof.ts.md#interface-findProof) | function | ×1 | ×1 | The proof whose id is `id` or starts with it. | `packages/agent-factory/src/central-worktree/proof.ts:177-179` |
| [`isHeldByTarget`](central-worktree/fork.ts.md#interface-isHeldByTarget) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/fork.ts | `packages/agent-factory/src/central-worktree/central.ts:185` |
| [`isHeldByTarget`](central-worktree/fork.ts.md#interface-isHeldByTarget) | function | ×1 | ×1 | Whether the target holds `commit` and every commit before it; a deleted target holds none. | `packages/agent-factory/src/central-worktree/fork.ts:156-158` |
| [`markedFiles`](central-worktree/sync.ts.md#interface-markedFiles) | re-export | ×1 | ×2 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:213` |
| [`markedFiles`](central-worktree/sync.ts.md#interface-markedFiles) | function | ×1 | ×2 | The files of the worktree that hold conflict markers HEAD does not, sorted. | `packages/agent-factory/src/central-worktree/sync.ts:206-208` |
| [`ownChangeBaseSince`](central-worktree/sync.ts.md#interface-ownChangeBaseSince) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:215` |
| [`ownChangeBaseSince`](central-worktree/sync.ts.md#interface-ownChangeBaseSince) | function | ×1 | ×1 | A commit whose diff to the branch's tip is only what the branch itself changed after `since`, a commit of its history:… | `packages/agent-factory/src/central-worktree/sync.ts:246-254` |
| [`proofsOf`](central-worktree/proof.ts.md#interface-proofsOf) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:195` |
| [`proofsOf`](central-worktree/proof.ts.md#interface-proofsOf) | function | ×1 | ×1 | The views of the proofs Pi session `origin` declared. | `packages/agent-factory/src/central-worktree/proof.ts:192-194` |
| [`proofsOfCommit`](central-worktree/proof.ts.md#interface-proofsOfCommit) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:196` |
| [`proofsOfCommit`](central-worktree/proof.ts.md#interface-proofsOfCommit) | function | ×1 | ×1 |  | `packages/agent-factory/src/central-worktree/proof.ts:270-273` |
| [`proveBranch`](central-worktree/proof.ts.md#interface-proveBranch) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:198` |
| [`proveBranch`](central-worktree/proof.ts.md#interface-proveBranch) | function | ×1 | ×1 | `gates.prove`: a new proof of `branch`'s tip in `repo` started, whatever proofs of it exist; answers its view. | `packages/agent-factory/src/central-worktree/proof.ts:225-229` |
| [`publishLanding`](central-worktree/land.ts.md#interface-publishLanding) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/land.ts | `packages/agent-factory/src/central-worktree/central.ts:186` |
| [`publishLanding`](central-worktree/land.ts.md#interface-publishLanding) | function | ×1 | ×1 | Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in, and… | `packages/agent-factory/src/central-worktree/land.ts:154-163` |
| [`recordedTargetGate`](central-worktree/proof.ts.md#interface-recordedTargetGate) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:202` |
| [`recordedTargetGate`](central-worktree/proof.ts.md#interface-recordedTargetGate) | function | ×1 | ×1 | `targetGate` from what is recorded, starting nothing; null when only a new proof can tell. | `packages/agent-factory/src/central-worktree/proof.ts:317-325` |
| [`redProof`](central-worktree/proof.ts.md#interface-redProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:200` |
| [`redProof`](central-worktree/proof.ts.md#interface-redProof) | function | ×1 | ×1 | The latest failing proof of `commit` in `repo` while no proof of it passed or runs. | `packages/agent-factory/src/central-worktree/proof.ts:286-290` |
| [`runProof`](central-worktree/proof.ts.md#interface-runProof) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:201` |
| [`runProof`](central-worktree/proof.ts.md#interface-runProof) | function | ×1 | ×1 | Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end, which it… | `packages/agent-factory/src/central-worktree/proof.ts:344-395` |
| [`syncDependents`](central-worktree/sync.ts.md#interface-syncDependents) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:217` |
| [`syncDependents`](central-worktree/sync.ts.md#interface-syncDependents) | function | ×1 | ×1 | Syncs every open branch that has `start` as target or source, then those that build on these, each once and after… | `packages/agent-factory/src/central-worktree/sync.ts:383-396` |
| [`syncWorktree`](central-worktree/sync.ts.md#interface-syncWorktree) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/sync.ts | `packages/agent-factory/src/central-worktree/central.ts:220` |
| [`syncWorktree`](central-worktree/sync.ts.md#interface-syncWorktree) | function | ×1 | ×1 | Merges `commit` into the worktree `root`; null when HEAD holds it already or a git operation is in progress. A merge,… | `packages/agent-factory/src/central-worktree/sync.ts:318-337` |
| [`targetGate`](central-worktree/proof.ts.md#interface-targetGate) | re-export | ×1 | ×1 | from packages/agent-factory/src/central-worktree/proof.ts | `packages/agent-factory/src/central-worktree/central.ts:203` |
| [`targetGate`](central-worktree/proof.ts.md#interface-targetGate) | function | ×1 | ×1 | Whether `commit` of `target` may be merged into the branches below it. One that no landing produced is proven… | `packages/agent-factory/src/central-worktree/proof.ts:309-314` |

**`targetMoved`** · `packages/agent-factory/src/central-worktree/central.ts:221` · re-export · ×9 files · ×10 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-targetMoved)

**`targetMoved`** · `packages/agent-factory/src/central-worktree/sync.ts:507-519` · function · ×9 files · ×10 uses

```ts
export async function targetMoved(cwd: string, target: string, env: RunnerEnv = process.env, origin: string | null = null): Promise<void>
```

Starts the detached run of `syncDependents` for `target` of the repository `cwd` lies in; a failure is only logged.
Session `origin` is told of the end of a proof the run starts.

**`CentralBranch`** · `packages/agent-factory/src/central-worktree/central.ts:28-41` · interface · ×8 files · ×14 uses

```ts
export interface CentralBranch
```

One central branch, whatever its kind.

**`ProofView`** · `packages/agent-factory/src/central-worktree/central.ts:207` · re-export · ×7 files · ×10 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-ProofView)

**`ProofView`** · `packages/agent-factory/src/central-worktree/proof.ts:66-76` · interface · ×7 files · ×10 uses

```ts
export interface ProofView extends ProofDeclaration
```

**`SyncConflict`** · `packages/agent-factory/src/central-worktree/central.ts:53-60` · type · ×6 files · ×10 uses

```ts
export type SyncConflict
```

**`proofView`** · `packages/agent-factory/src/central-worktree/central.ts:197` · re-export · ×6 files · ×7 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proofView)

**`proofView`** · `packages/agent-factory/src/central-worktree/proof.ts:145-147` · function · ×6 files · ×7 uses

```ts
export async function proofView(id: string): Promise<ProofView>
```

**`tipOf`** · `packages/agent-factory/src/central-worktree/central.ts:222` · re-export · ×6 files · ×13 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-tipOf)

**`tipOf`** · `packages/agent-factory/src/central-worktree/sync.ts:45-47` · function · ×6 files · ×13 uses

```ts
export function tipOf(repo: string, branch: string): Promise<string>
```

The commit `branch` of `repo` points at.

**`LandedCommits`** · `packages/agent-factory/src/central-worktree/central.ts:205` · re-export · ×5 files · ×6 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-LandedCommits)

**`LandedCommits`** · `packages/agent-factory/src/central-worktree/proof.ts:79-84` · interface · ×5 files · ×6 uses

```ts
export interface LandedCommits
```

Which commits the factory's own landings produced, read from records of higher areas.

**`RULES`** · `packages/agent-factory/src/central-worktree/central.ts:140-168` · constant · ×4 files · ×6 uses

```ts
export const RULES: Record<CentralKind, CentralRules>
```

The rules by kind; a wave of a plan has `PLAN_WAVE_RULES` instead.

**`SyncHooks`** · `packages/agent-factory/src/central-worktree/central.ts:224` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-SyncHooks)

**`SyncHooks`** · `packages/agent-factory/src/central-worktree/sync.ts:349-366` · interface · ×4 files · ×4 uses

```ts
export interface SyncHooks
```

What a kind hands in for its central branches.

**`SyncRecords`** · `packages/agent-factory/src/central-worktree/central.ts:225` · re-export · ×4 files · ×7 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-SyncRecords)

**`SyncRecords`** · `packages/agent-factory/src/central-worktree/sync.ts:524-530` · interface · ×4 files · ×7 uses

```ts
export interface SyncRecords
```

What only the records of waves and plans tell of commits; they lie in higher areas, so the caller hands it in.

**`cleanUpCentral`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](central-worktree/fork.ts.md#interface-cleanUpCentral)

**`cleanUpCentral`** · `packages/agent-factory/src/central-worktree/fork.ts:120-139` · function · ×4 files · ×4 uses

```ts
export async function cleanUpCentral(central: CentralBranch, options: CleanUpOptions = {}): Promise<CentralCleanUp>
```

Frees the central worktree and deletes the branch, unless the target lacks commits of it (`isBranchKept`).
- Idempotent: what is gone already is no failure
- Uncommitted changes that git does not ignore are committed first, or `refused` with everything left as it was
- A worktree outside the pool stays with a branch that is kept
- Finds the worktree itself, so `central.worktree` may be null for what a cut-off fork left

**`proveCentral`** · `packages/agent-factory/src/central-worktree/central.ts:199` · re-export · ×4 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proveCentral)

**`proveCentral`** · `packages/agent-factory/src/central-worktree/proof.ts:237-247` · function · ×4 files · ×4 uses

```ts
export async function proveCentral(repo: string, branch: string, commit: string, origin: string | null, env: RunnerEnv, options: ProofOptions = {}): Promise<string | null>
```

The id of the proof of `branch`'s tip `commit`; null when it is green without one (`needsProof`).
- A passed, flaky or running proof of the commit is reused, else a red one a gate failed (not with `provesRedAgain`),
  else a new one starts, its end told to session `origin`. So the proof answered may be `failing`
- One lock per commit, so callers at the same moment share the proof

**`syncCentral`** · `packages/agent-factory/src/central-worktree/central.ts:216` · re-export · ×4 files · ×7 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-syncCentral)

**`syncCentral`** · `packages/agent-factory/src/central-worktree/sync.ts:80-82` · function · ×4 files · ×7 uses

```ts
export async function syncCentral(central: CentralBranch, targetCommit?: string | null, proof?: SyncProof): Promise<CentralSync>
```

Merges the target and the tip of every source into the central branch.
- With `proof` only a green commit of the target is merged, else `deferred: "unproven"`; without, the commit as it is
- The caller holds what keeps its agents from writing meanwhile

Parameters
----------
targetCommit : string | null | undefined
    string -> this commit of the target
    null -> nothing of the target, only the sources
    undefined -> the target's tip

**`affectedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:210` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-affectedFiles)

**`affectedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:546-553` · function · ×3 files · ×4 uses

```ts
export async function affectedFiles(repo: string, commit: string | null, changed: readonly string[], touched: readonly string[]): Promise<string[]>
```

The changed files that matter to the touched ones, sorted: changed ∩ touched, plus each changed file a touched file
imports (repo-map's imports, read at `commit` of `repo`, null = its working tree). Empty = unaffected.

**`changedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:211` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-changedFiles)

**`changedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:533-535` · function · ×3 files · ×4 uses

```ts
export async function changedFiles(cwd: string, from: string, to: string): Promise<string[]>
```

Files `from..to` changes, sorted.

**`followLanding`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](central-worktree/land.ts.md#interface-followLanding)

**`followLanding`** · `packages/agent-factory/src/central-worktree/land.ts:169-179` · function · ×3 files · ×3 uses

```ts
export async function followLanding(central: CentralBranch, commit: string, followUp: LandingFollowUp): Promise<PushOutcome | null>
```

What follows the landing of `central` at `commit`, once the kind recorded it. Answers what the push did; null when
nothing was to be pushed. Throws when the hook does not start; the landing stands.

**`forkCentral`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](central-worktree/fork.ts.md#interface-forkCentral)

**`forkCentral`** · `packages/agent-factory/src/central-worktree/fork.ts:58-71` · function · ×3 files · ×3 uses

```ts
export async function forkCentral<Recorded>(fork: CentralFork, record: (central: CentralBranch) => Promise<Recorded>): Promise<Recorded>
```

Creates the branch at `base`, with its worktree, and runs `record` on it; answers what `record` does.
- `refused` for a branch that exists, `not_found` for an unknown base, `busy` without a free pi-slot
- A failure, also one of `record`, leaves neither branch nor worktree, or its error names what is left

**`landCentral`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](central-worktree/land.ts.md#interface-landCentral)

**`landCentral`** · `packages/agent-factory/src/central-worktree/land.ts:74-102` · function · ×3 files · ×3 uses

```ts
export async function landCentral(central: CentralBranch, landing: CentralLanding): Promise<LandingOutcome>
```

Lands `central` on its target.

**`proofRests`** · `packages/agent-factory/src/central-worktree/central.ts:193` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proofRests)

**`proofRests`** · `packages/agent-factory/src/central-worktree/proof.ts:182-184` · function · ×3 files · ×3 uses

```ts
export function proofRests(view: ProofView): boolean
```

It ends no more by itself: ended, or interrupted.

**`syncMessage`** · `packages/agent-factory/src/central-worktree/central.ts:218` · re-export · ×3 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-syncMessage)

**`syncMessage`** · `packages/agent-factory/src/central-worktree/sync.ts:571-583` · function · ×3 files · ×3 uses

```ts
export async function syncMessage({ cwd, from, to, files, conflicts, isDiffIncluded = true }: SyncMessageInput, { servedSpecifications }: Pick<SyncRecords, "servedSpecifications">): Promise<string>
```

The message of an affected sync: `conflicts` first (resolving them comes before one's own work), the waves merged
in `from..to` with the specifications they served, the subjects of the commits touching `files`, then each file's
diff, cut at `SYNC_DIFF_LINES` in total; a file cut or left out is named with the `git diff` that shows it.
Without `isDiffIncluded`, one `git diff` of all `files` stands in place of the diffs.

**`syncMoveError`** · `packages/agent-factory/src/central-worktree/central.ts:219` · re-export · ×3 files · ×4 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-syncMoveError)

**`syncMoveError`** · `packages/agent-factory/src/central-worktree/sync.ts:84-86` · function · ×3 files · ×4 uses

```ts
export function syncMoveError({ branch, target }: CentralBranch, output: string): FactoryError
```

**`CentralSource`** · `packages/agent-factory/src/central-worktree/central.ts:44-51` · interface · ×2 files · ×3 uses

```ts
export interface CentralSource
```

Another branch whose code a central branch builds on.

**`CentralSync`** · `packages/agent-factory/src/central-worktree/central.ts:172-183` · interface · ×2 files · ×3 uses

```ts
export interface CentralSync
```

**`isPublished`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](central-worktree/land.ts.md#interface-isPublished)

**`isPublished`** · `packages/agent-factory/src/central-worktree/land.ts:182-184` · function · ×2 files · ×2 uses

```ts
export async function isPublished(central: CentralBranch): Promise<boolean>
```

Whether a landing of the central branch is followed by the push and `hooks.after_land` (`rules.publishesOn`).

**`ownChangeBase`** · `packages/agent-factory/src/central-worktree/central.ts:214` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-ownChangeBase)

**`ownChangeBase`** · `packages/agent-factory/src/central-worktree/sync.ts:230-236` · function · ×2 files · ×2 uses

```ts
export async function ownChangeBase({ repo, branch, target, sources }: CentralBranch): Promise<string>
```

A commit whose diff to the branch's tip is only what the branch itself changed: the latest commit of the target it holds,
with those of its sources merged in. With sources it starts on the target's own line
(`heldFirstParentCommit`): a source that also landed there is a second merge base, whose lines must not win.
- The target's lines where those conflict, so what the branch resolved between them counts as its own change
- Creates commits without a ref, moves nothing

**`proofKind`** · `packages/agent-factory/src/central-worktree/central.ts:191` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proofKind)

**`proofKind`** · `packages/agent-factory/src/central-worktree/proof.ts:135-143` · constant · ×2 files · ×2 uses

```ts
export const proofKind: JobKind<ProofRecord>
```

A proof as a detached job.

**`proofNeedsAttention`** · `packages/agent-factory/src/central-worktree/central.ts:192` · re-export · ×2 files · ×3 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proofNeedsAttention)

**`proofNeedsAttention`** · `packages/agent-factory/src/central-worktree/proof.ts:187-189` · function · ×2 files · ×3 uses

```ts
export function proofNeedsAttention(view: ProofView): boolean
```

It waits for the supervisor: `failing` or interrupted.

**`proofsDir`** · `packages/agent-factory/src/central-worktree/central.ts:194` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proofsDir)

**`proofsDir`** · `packages/agent-factory/src/central-worktree/proof.ts:98-100` · function · ×2 files · ×2 uses

```ts
export function proofsDir(): string
```

**`removeLeftover`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](central-worktree/fork.ts.md#interface-removeLeftover)

**`removeLeftover`** · `packages/agent-factory/src/central-worktree/fork.ts:149-153` · function · ×2 files · ×2 uses

```ts
export async function removeLeftover(leftover: Omit<CentralBranch, "sources">): Promise<void>
```

Cleans up what a cut-off fork left under the name of a new central branch; `refused` when it holds work its target lacks.

**`touchedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:223` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-touchedFiles)

**`touchedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:538-540` · function · ×2 files · ×2 uses

```ts
export async function touchedFiles(root: string, base: string): Promise<string[]>
```

Files changed since `base` in `root`: committed plus uncommitted (tracked and untracked), sorted.

**`EndedProof`** · `packages/agent-factory/src/central-worktree/central.ts:204` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-EndedProof)

**`EndedProof`** · `packages/agent-factory/src/central-worktree/proof.ts:130` · type · ×1 files · ×1 uses

```ts
export type EndedProof
```

What `runProof` answers of the proof it ended.

**`PLAN_WAVE_RULES`** · `packages/agent-factory/src/central-worktree/central.ts:170` · constant · ×1 files · ×1 uses

```ts
export const PLAN_WAVE_RULES: CentralRules
```

**`commitConflicts`** · `packages/agent-factory/src/central-worktree/central.ts:212` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-commitConflicts)

**`commitConflicts`** · `packages/agent-factory/src/central-worktree/sync.ts:211-214` · function · ×1 files · ×1 uses

```ts
export async function commitConflicts(worktree: string, commit: string): Promise<string[]>
```

The files in which the commits of the worktree's HEAD conflict with `commit`, sorted.

**`detachOrphanedBranch`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](central-worktree/fork.ts.md#interface-detachOrphanedBranch)

**`detachOrphanedBranch`** · `packages/agent-factory/src/central-worktree/fork.ts:205-217` · function · ×1 files · ×1 uses

```ts
export async function detachOrphanedBranch(repo: string, branch: string): Promise<void>
```

Detaches HEAD in the pi-slot folder that has `branch` checked out while no live process holds its lease (a wave
runner died holding its review folder), so `git branch -D` may delete the branch.

**`failingProof`** · `packages/agent-factory/src/central-worktree/central.ts:189` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-failingProof)

**`failingProof`** · `packages/agent-factory/src/central-worktree/proof.ts:281-283` · function · ×1 files · ×1 uses

```ts
export async function failingProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo`, if one ended.

**`findProof`** · `packages/agent-factory/src/central-worktree/central.ts:190` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-findProof)

**`findProof`** · `packages/agent-factory/src/central-worktree/proof.ts:177-179` · function · ×1 files · ×1 uses

```ts
export async function findProof(id: string): Promise<string>
```

The proof whose id is `id` or starts with it.

**`isHeldByTarget`** · `packages/agent-factory/src/central-worktree/central.ts:185` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/fork.ts`](central-worktree/fork.ts.md#interface-isHeldByTarget)

**`isHeldByTarget`** · `packages/agent-factory/src/central-worktree/fork.ts:156-158` · function · ×1 files · ×1 uses

```ts
export async function isHeldByTarget({ repo, target }: Pick<CentralBranch, "repo" | "target">, commit: string): Promise<boolean>
```

Whether the target holds `commit` and every commit before it; a deleted target holds none.

**`markedFiles`** · `packages/agent-factory/src/central-worktree/central.ts:213` · re-export · ×1 files · ×2 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-markedFiles)

**`markedFiles`** · `packages/agent-factory/src/central-worktree/sync.ts:206-208` · function · ×1 files · ×2 uses

```ts
export async function markedFiles(worktree: string): Promise<string[]>
```

The files of the worktree that hold conflict markers HEAD does not, sorted.

**`ownChangeBaseSince`** · `packages/agent-factory/src/central-worktree/central.ts:215` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-ownChangeBaseSince)

**`ownChangeBaseSince`** · `packages/agent-factory/src/central-worktree/sync.ts:246-254` · function · ×1 files · ×1 uses

```ts
export async function ownChangeBaseSince(central: CentralBranch, since: string): Promise<string | null>
```

A commit whose diff to the branch's tip is only what the branch itself changed after `since`, a commit of its history:
`since` with the commits of the target and the sources the branch holds merged in.
- Conflict markers stay where those conflict with `since`, so every resolution of the branch is in the diff
- Null when such a conflict leaves a file without markers (one side deleted it, or it is binary): no base shows how the
  branch resolved it
- Creates commits without a ref, moves nothing

**`proofsOf`** · `packages/agent-factory/src/central-worktree/central.ts:195` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proofsOf)

**`proofsOf`** · `packages/agent-factory/src/central-worktree/proof.ts:192-194` · function · ×1 files · ×1 uses

```ts
export async function proofsOf(origin: string): Promise<ProofView[]>
```

The views of the proofs Pi session `origin` declared.

**`proofsOfCommit`** · `packages/agent-factory/src/central-worktree/central.ts:196` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proofsOfCommit)

**`proofsOfCommit`** · `packages/agent-factory/src/central-worktree/proof.ts:270-273` · function · ×1 files · ×1 uses

```ts
export async function proofsOfCommit(repo: string, commit: string): Promise<ProofView[]>
```

**`proveBranch`** · `packages/agent-factory/src/central-worktree/central.ts:198` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-proveBranch)

**`proveBranch`** · `packages/agent-factory/src/central-worktree/proof.ts:225-229` · function · ×1 files · ×1 uses

```ts
export async function proveBranch(repo: string, branch: string, origin: string | null, env: RunnerEnv): Promise<ProofView>
```

`gates.prove`: a new proof of `branch`'s tip in `repo` started, whatever proofs of it exist; answers its view.

**`publishLanding`** · `packages/agent-factory/src/central-worktree/central.ts:186` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/land.ts`](central-worktree/land.ts.md#interface-publishLanding)

**`publishLanding`** · `packages/agent-factory/src/central-worktree/land.ts:154-163` · function · ×1 files · ×1 uses

```ts
export async function publishLanding(repo: string, target: string, commit: string, { config, env, gates, plan = null, origin = null }: PublicationInput): Promise<Publication>
```

Pushes `commit`, landed on `target`, tells the target's dependents when the push brought another host's landing in,
and starts `hooks.after_land`. A hook that does not start is answered, not thrown: the push happened.

**`recordedTargetGate`** · `packages/agent-factory/src/central-worktree/central.ts:202` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-recordedTargetGate)

**`recordedTargetGate`** · `packages/agent-factory/src/central-worktree/proof.ts:317-325` · function · ×1 files · ×1 uses

```ts
export async function recordedTargetGate(repo: string, commit: string, landed: Partial<LandedCommits> = {}): Promise<TargetGate | null>
```

`targetGate` from what is recorded, starting nothing; null when only a new proof can tell.

**`redProof`** · `packages/agent-factory/src/central-worktree/central.ts:200` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-redProof)

**`redProof`** · `packages/agent-factory/src/central-worktree/proof.ts:286-290` · function · ×1 files · ×1 uses

```ts
export async function redProof(repo: string, commit: string): Promise<ProofView | undefined>
```

The latest failing proof of `commit` in `repo` while no proof of it passed or runs.

**`runProof`** · `packages/agent-factory/src/central-worktree/central.ts:201` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-runProof)

**`runProof`** · `packages/agent-factory/src/central-worktree/proof.ts:344-395` · function · ×1 files · ×1 uses

```ts
export async function runProof(id: string, stop: AbortSignal): Promise<EndedProof | null>
```

Runs proof `id`: worktree, `after_create`, `merge_gates`, then removes the worktree and records the end, which it
answers. One stopped by `stop` records no end and answers null: the proof reads as interrupted.

**`syncDependents`** · `packages/agent-factory/src/central-worktree/central.ts:217` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-syncDependents)

**`syncDependents`** · `packages/agent-factory/src/central-worktree/sync.ts:383-396` · function · ×1 files · ×1 uses

```ts
export async function syncDependents(repo: string, start: string, env: RunnerEnv, run: SyncRun): Promise<void>
```

Syncs every open branch that has `start` as target or source, then those that build on these, each once and after
everything it builds on.
- One run per start branch at a time, and at most one that waits for it: a call that finds one waiting returns at once,
  since that one reads all tips after this move
- A branch that fails is logged and holds back no other; a failure before any is reached is thrown

**`syncWorktree`** · `packages/agent-factory/src/central-worktree/central.ts:220` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/sync.ts`](central-worktree/sync.ts.md#interface-syncWorktree)

**`syncWorktree`** · `packages/agent-factory/src/central-worktree/sync.ts:318-337` · function · ×1 files · ×1 uses

```ts
export async function syncWorktree(exec: Exec, root: string, { branch, mainBranch }: Pick<Task, "branch" | "mainBranch">, commit: string): Promise<WorktreeSync | null>
```

Merges `commit` into the worktree `root`; null when HEAD holds it already or a git operation is in
progress. A merge, never a rebase: the branch's base becomes the synced commit, so its squash stays its own work.
- HEAD becomes a merge commit built without the worktree. A commit never holds markers: when HEAD itself conflicts
  with `commit`, nothing is synced and the conflict is answered
- The working tree gets `commit` merged into its snapshot (tracked and untracked files; ignored ones untouched):
  uncommitted work is kept, a file both sides changed holds conflict markers. The index is HEAD's afterwards
- All or nothing: a failing step puts back the snapshot and the HEAD before

**`targetGate`** · `packages/agent-factory/src/central-worktree/central.ts:203` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/central-worktree/proof.ts`](central-worktree/proof.ts.md#interface-targetGate)

**`targetGate`** · `packages/agent-factory/src/central-worktree/proof.ts:309-314` · function · ×1 files · ×1 uses

```ts
export async function targetGate(repo: string, target: string, commit: string, fallbackOrigin: string | null, env: RunnerEnv, landed: Partial<LandedCommits> = {}): Promise<TargetGate>
```

Whether `commit` of `target` may be merged into the branches below it. One that no landing produced is proven
(`proveCentral`) with `fallbackOrigin` told of its end: every commit the factory authored is green already, so the
author of an unproven commit is outside it.
