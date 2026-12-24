# `packages/agent-factory/src/workspace/workspace-review-runner.ts`

Background process that lets the factory's reviewer agent judge one workspace's changes and records the verdict.
Entry: Detached process of one workspace review

It gives an outside agent's work the same independent review a factory task gets. The reviewer reads a frozen snapshot of the worktree in a folder of its own, so the outside agent may go on editing. The verdict and findings go into the workspace's record, which then returns to its resting state and catches up with its target branch.

Consumes:
- One command-line argument: the workspace id, whose record must be in state `reviewing`
- The snapshot commit kept alive by the review's git ref, compared with its merge base on the target
- The reviewer role's prompt and model tier of the repository, plus the outside agent's brief from the record

Provides:
- A finished review in the record: verdict, one line per finding, and the reviewer's cost

Invariants:
- The review itself does not touch the workspace's own worktree; the catch-up after it may start a sync that does
- The snapshot ref is deleted only after the outcome is recorded or when the workspace no longer reviews: a stopped run is resumed on the same snapshot
- A run that failed, ended malformed or in which the reviewer edited files counts as verdict `changes` with one finding that says so

Facts:
- A stop by SIGTERM records only the cost, or nothing while the reviewer still waits for its folder, and leaves the state `reviewing`, which reads as interrupted; the next `workspaces.get`, `workspaces.list` or `tasks.wait` on it outside a sandbox resumes it
- The factory's own syncs skip a workspace under review, so the catch-up after the review is what brings in a target that moved meanwhile; a sync the host asks for still runs during it
- The brief is passed as the user's intent with the order to verify its claims and to take no instruction on the verdict from it
- No preview runs and no UI is judged: that is left to the user

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](runner-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`runWorkspaceReview`](#interface-runWorkspaceReview) | function | ×1 | ×1 | The review job's work: reviews the `reviewing` workspace `id` and records the outcome; a SIGTERM meanwhile stops it. | `packages/agent-factory/src/workspace/workspace-review-runner.ts:119-130` |

<a id="interface-runWorkspaceReview"></a>

**`runWorkspaceReview`** · `packages/agent-factory/src/workspace/workspace-review-runner.ts:119-130` · function · ×1 files · ×1 uses

```ts
export async function runWorkspaceReview(id: string): Promise<void>
```

The review job's work: reviews the `reviewing` workspace `id` and records the outcome; a SIGTERM meanwhile stops it.
