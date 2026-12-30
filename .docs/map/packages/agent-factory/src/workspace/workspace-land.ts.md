# `packages/agent-factory/src/workspace/workspace-land.ts`

Lands a workspace's work on its target branch: checks, commit message, merge, push and release.

A workspace is a worktree an agent outside the factory works in; this is how its work reaches the target branch. The request marks the workspace as landing and starts a background job, which can be resumed after a crash. The job lets the repository's checks repair the worktree, takes the stored commit message or asks the workspace's thread for one, merges as a factory task does, records who made the commit, and for the default branch pushes and starts the after-land hook. A refused landing returns the workspace to its open or conflict state with the reason and the way out.

Consumes:
- The factory configuration at the merge base: `gates`, `task_gates`, `gates_at_task_merge`, `protected`, `changelog`, `hooks.after_land`
- The commit message stored in the record; without one the record's `thread` is asked outside its conversation (engine `handoff`) for a value of the `commit_message` contract, however long ago it worked
- The changelog entry in the record, stored by its host; without one, what the thread's answer holds
- The record's `thread`, stored by the host: it is also the origin of the after-land hook, so it must be the id the session's notifier looks with (its Pi session id)
- The tool server's delivery records, by which a thread without a living Pi process still gets its notices

Provides:
- `lastLand` in the record: the landed commit with a `detail` when the branch keeps work that did not land or something after the landing failed (the record of landed commits, a refused push, a hook that did not start), or a refusal with reason (empty, conflict, gates, message, moved, failed) and a hint for the caller
- Restart of an interrupted landing or review by a read of the workspace, for callers outside a sandbox
- The cost of the thread's answer, added to the record's `costs` under the role `thread`
- A record of the landed commit with the record's `thread` as its coder
- The after-land hook and a refused push declared under the record's `thread`, so their end is due to that session as a notice; without a thread nobody is told
- A delivery record for the record's `thread` naming the land runner, unless a living process holds one, so the tool server delivers the notice once the recording process is gone

Invariants:
- At most one merge per landing: the intent is written before the target moves, and a resumed job whose target holds that commit only finishes the landing
- An error thrown after the target holds the commit is no refusal: the record stays `landing` so that a resume finishes it; an error inside the merge step, which answers it as `failed`, is recorded as a refusal even then
- The state `landing` is written under the job's lock, so no reader takes a fresh landing for an interrupted one
- The emptiness, conflict-marker and protected-path checks run before the repairing checks and again on the tree they leave
- Without a stored message or a usable answer of the thread the landing is refused as `message` before the merge step, naming `workspaces.commitMessage`
- A landing starts only while no session holds a turn lock of the workspace, else it fails as `busy` with the record unchanged; an agent that announces no turns is not seen. Check and state change share one hold of the record's lock

State:
- `workspace-lands/` in the factory home holds per workspace the job's lock, log and merge intent

Facts:
- A record without a thread, an unreachable engine or a failed handoff gives no message, so only a stored one lets the landing through
- A thread's answer that a commit cannot carry, a factory ID in it included, counts as none
- On the default branch with `changelog: true`, a stored message without a stored entry has the thread asked only if its last turn is at most 30 minutes old (its context still cached); the stored message still wins
- A missing changelog entry refuses nothing: the message's body stands in
- The delivery record is written after the after-land hook is declared, so a later look of the thread's Pi counts the hook as open work and keeps a record; a look already under way can still drop it
- A failure to write the delivery record is only logged and never fails or undoes the landing
- A failure to write the record of landed commits is named in `lastLand.detail` and never undoes the landing
- Uncommitted changes to protected paths refuse the landing as `failed`, naming them, also when gates are skipped: the merge's commit would leave them out. Protected changes committed on the branch do land
- What is edited in the worktree while it lands is committed onto the branch at the release; the branch stays and `lastLand.detail` names it
- The first run of `gates` exists for its repairs: its failure is only logged, the merge's own gates decide
- The merge runs `gates` and `task_gates`, but `task_gates` alone when `gates_at_task_merge` is off and there are any
- A landing that skips gates also skips the merge queue, but keeps the conflict, marker and protected-path checks, the push and the hook; the choice is stored for a resume
- Push and after-land hook run only when the target is the default branch, and their failure never undoes the landing
- An unexpected error keeps the recorded conflict, since the markers were not necessarily checked
- The question to the thread adds nothing to its conversation, although no turn may begin while landing
- When the release fails after the landing, the record stays `landed` and only the runner's log says why

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/landed-commits.ts`](../base/landed-commits.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/gate-progress.ts`](../task/gate-progress.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](workspace-land-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`landWorkspace`](#interface-landWorkspace) | function | ×2 | ×2 | The land job's work (its runner calls it): lands the `landing` workspace `id` or records why not. | `packages/agent-factory/src/workspace/workspace-land.ts:157-177` |
| [`readWorkspace`](#interface-readWorkspace) | function | ×2 | ×3 | The view of the workspace `id` (or a unique prefix) for a caller; its interrupted land or review starts again first. | `packages/agent-factory/src/workspace/workspace-land.ts:144-148` |
| [`landJob`](#interface-landJob) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-land.ts:91-99` |
| [`startLand`](#interface-startLand) | function | ×1 | ×1 | Puts the workspace in state `landing` at once and starts its land job; `busy` while an agent's turn runs in it. | `packages/agent-factory/src/workspace/workspace-land.ts:102-128` |
| [`recordLandIntent`](#interface-recordLandIntent) | function | ×0 | ×0 | Records the intent of the land's merge right before the target moves; the resume reads it. | `packages/agent-factory/src/workspace/workspace-land.ts:151-154` |

<a id="interface-landWorkspace"></a>

**`landWorkspace`** · `packages/agent-factory/src/workspace/workspace-land.ts:157-177` · function · ×2 files · ×2 uses

```ts
export async function landWorkspace(id: string, env: RunnerEnv): Promise<void>
```

The land job's work (its runner calls it): lands the `landing` workspace `id` or records why not.

<a id="interface-readWorkspace"></a>

**`readWorkspace`** · `packages/agent-factory/src/workspace/workspace-land.ts:144-148` · function · ×2 files · ×3 uses

```ts
export async function readWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceView>
```

The view of the workspace `id` (or a unique prefix) for a caller; its interrupted land or review starts again first.

<a id="interface-landJob"></a>

**`landJob`** · `packages/agent-factory/src/workspace/workspace-land.ts:91-99` · constant · ×1 files · ×1 uses

```ts
export const landJob: JobKind<WorkspaceRecord>
```

<a id="interface-startLand"></a>

**`startLand`** · `packages/agent-factory/src/workspace/workspace-land.ts:102-128` · function · ×1 files · ×1 uses

```ts
export async function startLand(id: string, env: RunnerEnv, { skipsGates = false } = {}): Promise<WorkspaceRecord>
```

Puts the workspace in state `landing` at once and starts its land job; `busy` while an agent's turn runs in it.

<a id="interface-recordLandIntent"></a>

**`recordLandIntent`** · `packages/agent-factory/src/workspace/workspace-land.ts:151-154` · function · ×0 files · ×0 uses

```ts
export async function recordLandIntent(id: string, intent: MergeIntentData): Promise<void>
```

Records the intent of the land's merge right before the target moves; the resume reads it.
