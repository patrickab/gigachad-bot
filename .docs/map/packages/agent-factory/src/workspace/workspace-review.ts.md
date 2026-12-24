# `packages/agent-factory/src/workspace/workspace-review.ts`

Starts and resumes the review of a workspace's changes by the factory's reviewer agent.

On request it freezes the worktree, open work included, as a snapshot commit, marks the workspace as reviewing and starts the background process that runs the reviewer. A review whose process died is started again on the same snapshot.

Consumes:
- An open workspace whose target branch still exists; a workspace with conflict markers is refused

Provides:
- The review job's definition: its lock, log, and when it counts as ended
- The names of the review's directory and snapshot ref, which the runner shares

Invariants:
- The job counts as running while the record's state is `reviewing`: the runner leaves that state before it gives up its lock
- The snapshot stays alive through a git ref until the runner has recorded the outcome

State:
- `workspace-reviews/<id>/` in the factory home holds the lock, log and reviewer session
- The brief and result live in the workspace record's `review`; the snapshot ref in the repository under `refs/factory/workspace-reviews/`

Facts:
- The state is checked again when the record is written under its lock; when it changed meanwhile, the fresh snapshot ref is dropped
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
| [`dropReviewSnapshot`](#interface-dropReviewSnapshot) | function | ×1 | ×2 |  | `packages/agent-factory/src/workspace/workspace-review.ts:27-29` |
| [`resumeReview`](#interface-resumeReview) | function | ×1 | ×1 | Starts an interrupted review of a `reviewing` workspace again; nothing while its job runs. | `packages/agent-factory/src/workspace/workspace-review.ts:79-86` |
| [`reviewDir`](#interface-reviewDir) | constant | ×1 | ×1 | The directory of a workspace's review job: its lock, log and the reviewer's session dir. | `packages/agent-factory/src/workspace/workspace-review.ts:22` |
| [`reviewJob`](#interface-reviewJob) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-review.ts:31-39` |
| [`reviewSnapshotRef`](#interface-reviewSnapshotRef) | constant | ×1 | ×1 | The ref that keeps the snapshot of the reviewed worktree alive while its review runs. | `packages/agent-factory/src/workspace/workspace-review.ts:25` |
| [`startReview`](#interface-startReview) | function | ×1 | ×1 | Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`… | `packages/agent-factory/src/workspace/workspace-review.ts:42-71` |

<a id="interface-dropReviewSnapshot"></a>

**`dropReviewSnapshot`** · `packages/agent-factory/src/workspace/workspace-review.ts:27-29` · function · ×1 files · ×2 uses

```ts
export async function dropReviewSnapshot(repo: string, id: string): Promise<void>
```

<a id="interface-resumeReview"></a>

**`resumeReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:79-86` · function · ×1 files · ×1 uses

```ts
export async function resumeReview(record: WorkspaceRecord, env: RunnerEnv): Promise<void>
```

Starts an interrupted review of a `reviewing` workspace again; nothing while its job runs.

<a id="interface-reviewDir"></a>

**`reviewDir`** · `packages/agent-factory/src/workspace/workspace-review.ts:22` · constant · ×1 files · ×1 uses

```ts
export const reviewDir
```

The directory of a workspace's review job: its lock, log and the reviewer's session dir.

<a id="interface-reviewJob"></a>

**`reviewJob`** · `packages/agent-factory/src/workspace/workspace-review.ts:31-39` · constant · ×1 files · ×1 uses

```ts
export const reviewJob: JobKind<WorkspaceRecord>
```

<a id="interface-reviewSnapshotRef"></a>

**`reviewSnapshotRef`** · `packages/agent-factory/src/workspace/workspace-review.ts:25` · constant · ×1 files · ×1 uses

```ts
export const reviewSnapshotRef
```

The ref that keeps the snapshot of the reviewed worktree alive while its review runs.

<a id="interface-startReview"></a>

**`startReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:42-71` · function · ×1 files · ×1 uses

```ts
export async function startReview(id: string, brief: string | undefined, env: RunnerEnv): Promise<WorkspaceRecord>
```

Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief` counts as none.
