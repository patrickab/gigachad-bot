# `packages/agent-factory/src/workspace/workspace-review.ts`

Starts and resumes the review of a workspace's changes by the factory's reviewer agent.

A workspace is a worktree an agent outside the factory works in. On request this freezes the worktree, open work included, as a snapshot commit, marks the workspace as reviewing and starts the background process that runs the reviewer; the outside agent may go on editing meanwhile. A review whose process died is started again on the same snapshot, and one whose approval still holds is not repeated.

Consumes:
- An open workspace whose target branch still exists; a workspace in another state, such as one with conflict markers, is refused
- An optional brief from the outside agent for the reviewer; a blank one counts as none

Provides:
- The review job's definition: its lock, log, and when it counts as ended
- The names of the review's directory and snapshot ref, which the runner shares
- The open workspace as it is, with no job started, while its last approval covers the same worktree tree, target tip and merge base

Invariants:
- While the record's state is `reviewing` the job counts as running with its lock held and as interrupted without: the runner must leave that state before it gives up its lock
- The snapshot's git ref must stay until the review ended, so that a resumed review judges the same state

State:
- `workspace-reviews/<id>/` in the factory home holds the lock, log and reviewer session
- The brief and result live in the workspace record's `review`, what was judged in its `reviewed`; the snapshot ref in the repository under `refs/factory/workspace-reviews/`

Facts:
- A new brief is ignored while the last approval still holds: no review runs
- The state is checked again when the record is written; when it changed meanwhile, the fresh snapshot ref is dropped
- A job that is discarded at its start gives the record back its previous review and its resting state
- Two readers may resume the same review at once: the one that finds the lock taken does nothing

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dropReviewSnapshot`](#interface-dropReviewSnapshot) | function | ×1 | ×2 |  | `packages/agent-factory/src/workspace/workspace-review.ts:29-31` |
| [`resumeReview`](#interface-resumeReview) | function | ×1 | ×1 | Starts an interrupted review of a `reviewing` workspace again; nothing while its job runs. | `packages/agent-factory/src/workspace/workspace-review.ts:105-112` |
| [`reviewDir`](#interface-reviewDir) | constant | ×1 | ×1 | The directory of a workspace's review job: its lock, log and the reviewer's session dir. | `packages/agent-factory/src/workspace/workspace-review.ts:24` |
| [`reviewJob`](#interface-reviewJob) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-review.ts:33-41` |
| [`reviewSnapshotRef`](#interface-reviewSnapshotRef) | constant | ×1 | ×1 | The ref that keeps the snapshot of the reviewed worktree alive while its review runs. | `packages/agent-factory/src/workspace/workspace-review.ts:27` |
| [`startReview`](#interface-startReview) | function | ×1 | ×1 | Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`… | `packages/agent-factory/src/workspace/workspace-review.ts:61-97` |

<a id="interface-dropReviewSnapshot"></a>

**`dropReviewSnapshot`** · `packages/agent-factory/src/workspace/workspace-review.ts:29-31` · function · ×1 files · ×2 uses

```ts
export async function dropReviewSnapshot(repo: string, id: string): Promise<void>
```

<a id="interface-resumeReview"></a>

**`resumeReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:105-112` · function · ×1 files · ×1 uses

```ts
export async function resumeReview(record: WorkspaceRecord, env: RunnerEnv): Promise<void>
```

Starts an interrupted review of a `reviewing` workspace again; nothing while its job runs.

<a id="interface-reviewDir"></a>

**`reviewDir`** · `packages/agent-factory/src/workspace/workspace-review.ts:24` · constant · ×1 files · ×1 uses

```ts
export const reviewDir
```

The directory of a workspace's review job: its lock, log and the reviewer's session dir.

<a id="interface-reviewJob"></a>

**`reviewJob`** · `packages/agent-factory/src/workspace/workspace-review.ts:33-41` · constant · ×1 files · ×1 uses

```ts
export const reviewJob: JobKind<WorkspaceRecord>
```

<a id="interface-reviewSnapshotRef"></a>

**`reviewSnapshotRef`** · `packages/agent-factory/src/workspace/workspace-review.ts:27` · constant · ×1 files · ×1 uses

```ts
export const reviewSnapshotRef
```

The ref that keeps the snapshot of the reviewed worktree alive while its review runs.

<a id="interface-startReview"></a>

**`startReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:61-97` · function · ×1 files · ×1 uses

```ts
export async function startReview(id: string, brief: string | undefined, env: RunnerEnv): Promise<WorkspaceRecord>
```

Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`
counts as none. Answers the open workspace as it is while its approval still holds.
