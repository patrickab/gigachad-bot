# `packages/agent-factory/src/actions/actions-workspaces.ts`

Actions on workspaces, long-lived worktrees outside agents work in: open, sync, review, land, rename, release

A workspace lets an agent the factory does not run, such as a chat thread, work on its own branch and still land through the factory's checks. Landing and review run in the background; a caller can wait for them with the tasks' wait action or, as gigachad's backend does, watch the records.

Consumes:
- Workspace records and the jobs that sync, land and review them
- The shared read of a workspace, which restarts an interrupted landing or review first
- A registered repository
- The shape of an earlier finding with its answer and ruling from `agents/contracts`, for the review's `earlier`
- The commit title and body rules of `agents/contracts`, told to whoever stores a commit message

Provides:
- The workspace view after each operation
- The branches a workspace can fork from and land on
- A way to go on with an ended workspace's work: opening one from a released or landed one
- A way to report a target branch moved outside the factory, so dependent worktrees are brought up to it
- Storage of the landing's commit message and changelog entry, or of the thread that can write them

Invariants:
- Reading one or listing writes nothing unless it resumes an interrupted job: gigachad's backend watches the records, and open pages read again on each change

Facts:
- Reading one or listing restarts a landing or review interrupted by a restart, which is why both count as mutating
- Which state accepts which action is decided in src/workspace/workspaces.ts, not here
- Without a stored commit message the landing asks the thread named through `workspaces.changelog`, and without a valid answer it is refused before anything is committed
- A workspace opened from a released one works on its branch, or on a fresh branch from it while another worktree has it checked out; one opened from a landed one starts afresh from the target
- Syncing belongs at the agent's turn boundary, never while its tool runs; it merges, so conflicts are left as markers in the files
- The factory does not carry findings from one finished review into the next: the caller of a review passes the earlier ones each time
- Landing on a branch other than the default neither pushes nor runs the after-landing commands, and records no changelog entry
- Skipping the gates lands ahead of the merge queue and is meant only for an explicit request of the user

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WORKSPACES`](#interface-WORKSPACES) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-workspaces.ts:35-204` |

<a id="interface-WORKSPACES"></a>

**`WORKSPACES`** · `packages/agent-factory/src/actions/actions-workspaces.ts:35-204` · constant · ×0 files · ×0 uses

```ts
export const WORKSPACES
```
