# `packages/agent-factory/src/task/merge.ts`

Hands a landing to the merge queue and turns its answer into a result: merged, failed, conflict, gate failure and more.

The last step of a passed task, and also how waves, plans and workspaces land. The package `merge-queue` owns the order of merges per target, batches, retries and the move of the target; this file says, through its callbacks, what each step does to the branch. Preparing the branch, building the landing commit and the after-merge hooks each live in a module of their own beside it.

Consumes:
- `merge` of the package `merge-queue`: turn per target, batch verdicts, retries, move of the target under the merge lock
- The repository's factory config: merge gates, `merge_batch`, protected paths, after-merge hooks, whether to render the map and `CHANGELOG.md`
- The branch steps of `prepare-branch.ts`, the landing commit of `landing-commit.ts`, the hooks of `after-merge.ts`
- The gate runner and memory-store's changelog log

Provides:
- A merge outcome that never throws: merged, failed, conflict, gate failed, dirty or conflict markers
- A caller states what lands (the committed worktree as one commit, or a merge commit of the branch) and which gates it passes (full suite, a change's own, none)
- Notice of the irreversible step right before it, so a resume can tell whether it happened
- One merge fact per landed task, with changed lines per file
- Changelog entries of a landing on the repository's default branch, in its log and, where configured, in `CHANGELOG.md`

Invariants:
- Where merge gates apply, the landed tree is the gated one, but for rendered map pages and the changelog, which no gate judges; a landing with gates `none` lands ungated
- The batch key is `JSON.stringify([gates, isTaskGates, isOwnTestsOnly])` with two booleans: older factory releases share the queue, and another text never shares a run with them
- A merge of a folder that links checkouts of other repositories never shares a gate run
- Only a landing with gates `none` skips the queue; an empty gate list of another kind still waits for its turn
- A wave or plan lands as a merge commit of the target's tip it was gated on and the branch's last commit, also when no file differs: whoever builds on it waits for a target that holds that commit
- A conflict task's commit has the target's tip and the commit it merges in as parents, also when no file differs; the second is set after the gates, since the squash and rebase before them would drop it
- The change's gates (`FACTORY_BASE`, `FACTORY_CHANGED`) judge a conflict task against its base with the markers, so what the conflicting commit brought never counts as its change

Facts:
- The package calls `refreshTarget` only after the gates, so each attempt's preparation calls it too
- The target is brought in once before queueing, so a conflict never takes a place in the queue
- A merge holds its target's turn through gates, move and after-merge hooks
- Gates are skipped when `roundGates` (`config.gates` for the full suite) equal them on the same base and tree, or the full suite's `provenCommit` is the commit to land
- After-merge hooks run only when the target is checked out in the primary checkout and a lockfile changed; a failing one is reported on a merge that stays landed
- An open rebase found at the start fails the merge and is never aborted: it may hold the coder's resolution
- A failed map or changelog render does not stop the landing
- The changelog log is written after the move: a process that dies in between leaves the entry out of the log
- Changelog entries of a landing on any branch but the default one are dropped here
- A branch that lands as a merge commit is judged against the target's tip it holds, also when it started on a stack commit of an earlier release
- Leftover conflict markers of a conflict task are looked for against the target commit its branch holds: its own base holds the markers it started on
- A conflict task whose commit the target holds already lands as an ordinary one-commit change: so ends a conflict an earlier release recorded

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](../base/dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](after-merge.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](gates.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](landing-commit.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](land-hook.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](upstream.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GateRequirement`](#interface-GateRequirement) | type | ×4 | ×9 | The gates a merge passes in the queue. | `packages/agent-factory/src/task/merge.ts:60-69` |
| [`MergeResult`](#interface-MergeResult) | type | ×3 | ×3 | How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the… | `packages/agent-factory/src/task/merge.ts:129-135` |
| [`FailedGateRun`](#interface-FailedGateRun) | type | ×2 | ×2 | The gate run of a failed merge gate: its `failing` step is set. | `packages/agent-factory/src/task/merge.ts:117` |
| [`MergeOutcome`](#interface-MergeOutcome) | interface | ×2 | ×2 |  | `packages/agent-factory/src/task/merge.ts:137-140` |
| [`mergeTask`](#interface-mergeTask) | function | ×2 | ×2 |  | `packages/agent-factory/src/task/merge.ts:393-400` |
| [`requiredGates`](#interface-requiredGates) | function | ×2 | ×3 | The commands `required` stands for under `config`. | `packages/agent-factory/src/task/merge.ts:72-81` |
| [`MergeRecord`](#interface-MergeRecord) | type | ×1 | ×2 | Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan… | `packages/agent-factory/src/task/merge.ts:45` |
| [`WhatLands`](#interface-WhatLands) | type | ×1 | ×1 | What a merge puts on the target, as `CentralRules.landsAs` names it. `committed-worktree` commits the worktree as one… | `packages/agent-factory/src/task/merge.ts:51-57` |
| [`MergeInput`](#interface-MergeInput) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/merge.ts:83-114` |

<a id="interface-GateRequirement"></a>

**`GateRequirement`** · `packages/agent-factory/src/task/merge.ts:60-69` · type · ×4 files · ×9 uses

```ts
export type GateRequirement
```

The gates a merge passes in the queue.

<a id="interface-MergeResult"></a>

**`MergeResult`** · `packages/agent-factory/src/task/merge.ts:129-135` · type · ×3 files · ×3 uses

```ts
export type MergeResult
```

How a merge ended. `merged`: the main branch is at the task's commit (`merge.ok`). `failed`: nothing was merged, the
`factory-merge` data says why. `conflict`: bringing the main branch in (`integrateTarget`) conflicted on `files` and was aborted.
`gate_failed`: a merge gate failed on the rebased branch. `dirty`: the worktree of a branch landed as it is held more
than HEAD's tree before its merge, or its tracked files differ from HEAD after its merge gates, which then passed on a
tree the target would not get. Nothing was merged after any of these. A `failed` move that collided with the target
checkout's uncommitted changes names their files (`checkoutCollides`); that checkout is as it was. One whose target
moved on each attempt is marked `movedEveryAttempt`. `conflict_markers`: the change's added lines hold a merge's
conflict markers in `files`.

<a id="interface-FailedGateRun"></a>

**`FailedGateRun`** · `packages/agent-factory/src/task/merge.ts:117` · type · ×2 files · ×2 uses

```ts
export type FailedGateRun
```

The gate run of a failed merge gate: its `failing` step is set.

<a id="interface-MergeOutcome"></a>

**`MergeOutcome`** · `packages/agent-factory/src/task/merge.ts:137-140` · interface · ×2 files · ×2 uses

```ts
export interface MergeOutcome
```

<a id="interface-mergeTask"></a>

**`mergeTask`** · `packages/agent-factory/src/task/merge.ts:393-400` · function · ×2 files · ×2 uses

```ts
export async function mergeTask(input: MergeInput): Promise<MergeOutcome>
```

<a id="interface-requiredGates"></a>

**`requiredGates`** · `packages/agent-factory/src/task/merge.ts:72-81` · function · ×2 files · ×3 uses

```ts
export function requiredGates(required: GateRequirement, config: FactoryConfig): string[][]
```

The commands `required` stands for under `config`.

<a id="interface-MergeRecord"></a>

**`MergeRecord`** · `packages/agent-factory/src/task/merge.ts:45` · type · ×1 files · ×2 uses

```ts
export type MergeRecord
```

Whose merge it is: its gate runs' record, and the task's id for its merge fact (null: no merge fact, a wave or plan landing).

<a id="interface-WhatLands"></a>

**`WhatLands`** · `packages/agent-factory/src/task/merge.ts:51-57` · type · ×1 files · ×1 uses

```ts
export type WhatLands
```

What a merge puts on the target, as `CentralRules.landsAs` names it. `committed-worktree` commits the worktree as one
commit (a task, a workspace); `merge-commit` merges the branch's commits as they are, from a clean worktree.

<a id="interface-MergeInput"></a>

**`MergeInput`** · `packages/agent-factory/src/task/merge.ts:83-114` · interface · ×0 files · ×0 uses

```ts
export interface MergeInput
```
