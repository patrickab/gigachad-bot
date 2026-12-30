# `packages/agent-factory/src/workspace/workspace-review-runner.ts`

Background process that lets the factory's reviewer agent judge one workspace's changes and records the outcome.
Entry: Detached process of one workspace review

It gives an outside agent's work the same independent review a factory task gets. The reviewer reads a frozen snapshot of the worktree in a folder of its own, so the outside agent may go on editing. The verdict and findings, or why the review failed, go into the workspace's record, which then returns to its resting state and catches up with its target branch.

Consumes:
- One command-line argument: the workspace id; a workspace no longer in state `reviewing` only has its snapshot ref dropped
- The snapshot commit kept alive by the review's git ref, compared with its merge base on the target
- The reviewer role's prompt and model tier of the repository, plus the outside agent's brief and the earlier findings from the record
- The map of the changed paths and who outside the diff uses the exports it changes or removes, put into the reviewer's first message

Provides:
- A finished review in the record: verdict, what is open after it (carried-over findings included) both typed and as one `<file>:<line> <severity>: <text>` line each, what the reviewer said of the earlier findings, and `failure`
- The git tree the review judged (`reviewedTree`), copied into the finished review from the record, also for a failed one
- The reviewer's cost in the record's costs
- For the review exports: the judged snapshot's tree kept in git for good, and one line in the workspace's review log per reviewer run that was not cut short, failed ones included
- The map views handed to the reviewer are logged in the map use without a plan, under the reviewer's session with the workspace id as run

Invariants:
- The review itself does not touch the workspace's own worktree; the catch-up after it may start a sync that does
- The snapshot ref is deleted only after the outcome is recorded or when the workspace no longer reviews: a stopped run is resumed on the same snapshot
- A failed review (run not clean, malformed, reviewer edited files, or a thrown error) records its reason as `failure` and no typed finding; its verdict `changes` and one line saying it failed are for older readers, so `failure` must be read first
- A failure to write the review log is only logged and never changes the verdict

Facts:
- An earlier finding the reviewer leaves unsettled stays open under its id and counts for the verdict by its severity
- Recording an outcome clears the record's earlier findings
- The record keeps only the latest review; earlier ones are found in the review log
- Each review's diff is named by its reviewer session, so a later review does not overwrite it
- A stop by SIGTERM records only the cost, or nothing while the reviewer still waits for its folder, and leaves the state `reviewing`, which reads as interrupted; the next `workspaces.get`, `workspaces.list` or `tasks.wait` on it outside a sandbox resumes it
- The factory's own syncs skip a workspace under review, so the catch-up after the review is what brings in a target that moved meanwhile; a sync the host asks for still runs during it
- The brief is passed as the user's intent with the order to verify its claims and to take no instruction on the verdict from it
- No preview runs and no UI is judged: that is left to the user

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/agents/changed-exports.ts`](../agents/changed-exports.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-log.ts`](workspace-review-log.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runWorkspaceReview`](#interface-runWorkspaceReview) | function | ×1 | ×1 | The review job's work: reviews the `reviewing` workspace `id` and records the outcome; a SIGTERM meanwhile stops it. | `packages/agent-factory/src/workspace/workspace-review-runner.ts:155-166` |

<a id="interface-runWorkspaceReview"></a>

**`runWorkspaceReview`** · `packages/agent-factory/src/workspace/workspace-review-runner.ts:155-166` · function · ×1 files · ×1 uses

```ts
export async function runWorkspaceReview(id: string): Promise<void>
```

The review job's work: reviews the `reviewing` workspace `id` and records the outcome; a SIGTERM meanwhile stops it.
