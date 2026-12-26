# `packages/agent-factory/src/workspace`

Gives agents outside the factory a long-lived branch and folder, keeps it current, reviews it and lands it.

An outside host such as gigachad opens a workspace, a prepared git worktree on a branch of its own, so that its agent works apart from others and still gets the factory's checks, reviewer and merge. The factory ends one only by a landing or an explicit release, never by age, because it may hold the only copy of its work.

One JSON record per workspace in the factory home holds its state and is changed only under its lock. A request to land or review marks the record and starts a background process, except a review while the last approval still holds; if that process dies before the landing or review ended, the next `workspaces.get`, `workspaces.list` or `tasks.wait` on it outside a sandbox (an app's preview) starts it again. A landing merges after the blocking checks, which a request can skip, and the same process then follows the repository's full checks, if it has any, on the landed commit: a failing check there never undoes the landing, but on the default branch it starts a repair task unless one is unfinished or the environment caused the failure. When a target branch moved or was proved, another background process (`target-moved-runner.ts`) has the shared sync of `central/` bring the branch's tip, once it counts as green, to the open plans, building waves and resting workspaces on it, and their tips to what lands on those; a workspace that was busy catches up between two steps of its turn or once its turn or review ended. Sessions with the factory's Pi extension mark their turns with lock files, which keep syncs from changing files under a running tool and make a landing or release fail as busy; an agent that marks no turns is not seen, and a workspace in which no session ever announced itself gets no automatic sync.

## Boundaries

- May import base, central, pool, agents, task, wave and plan; those must not import it, except from tests and test kits
- Used by the factory's actions, Pi integration and views

## Where to change

- Change what is checked or repaired before a landing's merge, how its commit message is found or how a refusal is told: `packages/agent-factory/src/workspace/workspace-land.ts`
- Change which kinds of branches a move of a target branch brings up to date: `packages/agent-factory/src/workspace/target-moved-runner.ts`
- Change what an agent is told about conflicts and merged changes during its turn: `packages/agent-factory/src/workspace/workspace-sync.ts`
- Change when a turn may begin, or what a running turn keeps out: `packages/agent-factory/src/workspace/workspace-turns.ts`, `packages/agent-factory/src/workspace/workspaces.ts`
- Change what the reviewer is given or how its verdict is recorded: `packages/agent-factory/src/workspace/workspace-review-runner.ts`
- Add a field to the workspace record or its published view: `packages/agent-factory/src/workspace/workspaces.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                                    | Description |
| ----------------------------------------------------------------------- | --- |
| [`runner-test-kit.ts`](workspace/runner-test-kit.ts.md)                 | Test helper that runs the factory's background processes inside the test process, so tests need not boot them. |
| [`target-moved-runner.ts`](workspace/target-moved-runner.ts.md)         | Background process started when a target branch moved; syncs the plans, waves and workspaces that land on it. |
| [`workspace-full-run.ts`](workspace/workspace-full-run.ts.md)           | Runs the repository's full checks after a workspace landed and starts a repair task when they fail. |
| [`workspace-land-runner.ts`](workspace/workspace-land-runner.ts.md)     | Background process that lands one workspace on its target branch and then follows the full checks to their end. |
| [`workspace-land.ts`](workspace/workspace-land.ts.md)                   | Lands a workspace's work on its target branch: checks, commit message, merge, push and release. |
| [`workspace-review-runner.ts`](workspace/workspace-review-runner.ts.md) | Background process that lets the factory's reviewer agent judge one workspace's changes and records the verdict. |
| [`workspace-review.ts`](workspace/workspace-review.ts.md)               | Starts and resumes the review of a workspace's changes by the factory's reviewer agent. |
| [`workspace-sync.ts`](workspace/workspace-sync.ts.md)                   | Merges new commits of the target branch into a workspace's worktree without disturbing a running agent. |
| [`workspace-turns.ts`](workspace/workspace-turns.ts.md)                 | Marks which agent sessions work in a workspace right now, so no sync, landing or release interferes with them. |
| [`workspaces.ts`](workspace/workspaces.ts.md)                           | Stores, opens, renames and releases workspaces: long-lived worktrees for agents outside the factory. |

## Entry points

- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](workspace/target-moved-runner.ts.md) — Detached process that syncs the dependents of a moved target branch
- [`packages/agent-factory/src/workspace/workspace-land-runner.ts`](workspace/workspace-land-runner.ts.md) — Detached process of one workspace landing
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace/workspace-review-runner.ts.md) — Detached process of one workspace review

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central/`](central.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Imported by

- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/central/`](central.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workspaceView`](workspace/workspaces.ts.md#interface-workspaceView) | function | ×3 | ×11 | The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as… | `packages/agent-factory/src/workspace/workspaces.ts:161-165` |
| [`findWorkspace`](workspace/workspaces.ts.md#interface-findWorkspace) | function | ×2 | ×7 | By id or a unique prefix; `not_found` else. | `packages/agent-factory/src/workspace/workspaces.ts:126-128` |
| [`listWorkspaces`](workspace/workspaces.ts.md#interface-listWorkspaces) | function | ×2 | ×2 | The workspaces that hold a worktree, oldest first; `repo` a primary checkout. | `packages/agent-factory/src/workspace/workspaces.ts:131-136` |
| [`openWorkspace`](workspace/workspaces.ts.md#interface-openWorkspace) | function | ×2 | ×2 | A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks… | `packages/agent-factory/src/workspace/workspaces.ts:237-269` |
| [`resumeWorkspaceJob`](workspace/workspace-land.ts.md#interface-resumeWorkspaceJob) | function | ×2 | ×3 | Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox. | `packages/agent-factory/src/workspace/workspace-land.ts:121-125` |
| [`WorkspaceRecord`](workspace/workspaces.ts.md#interface-WorkspaceRecord) | interface | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspaces.ts:38-72` |
| [`announceSession`](workspace/workspace-turns.ts.md#interface-announceSession) | function | ×1 | ×2 | From now on the sessions working in the workspace announce their turns. | `packages/agent-factory/src/workspace/workspace-turns.ts:32-34` |
| [`beginTurn`](workspace/workspace-turns.ts.md#interface-beginTurn) | function | ×1 | ×1 | Marks `session`'s turn as running, once no sync runs; `refused` from the workspace's landing on until that failed. | `packages/agent-factory/src/workspace/workspace-turns.ts:37-44` |
| [`catchUp`](workspace/workspace-sync.ts.md#interface-catchUp) | function | ×1 | ×1 | Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by. | `packages/agent-factory/src/workspace/workspace-sync.ts:69-72` |
| [`endTurn`](workspace/workspace-turns.ts.md#interface-endTurn) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-turns.ts:46-48` |
| [`releaseWorkspace`](workspace/workspaces.ts.md#interface-releaseWorkspace) | function | ×1 | ×1 | Frees the workspace's slot; its open work committed onto its branch first. The branch stays while it holds commits its… | `packages/agent-factory/src/workspace/workspaces.ts:302-308` |
| [`renameCentralBranch`](workspace/workspaces.ts.md#interface-renameCentralBranch) | function | ×1 | ×1 | Renames the workspace's central branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed… | `packages/agent-factory/src/workspace/workspaces.ts:345-360` |
| [`startLand`](workspace/workspace-land.ts.md#interface-startLand) | function | ×1 | ×1 | Puts the workspace in state `landing` at once and starts its land job; `busy` while an agent's turn runs in it. | `packages/agent-factory/src/workspace/workspace-land.ts:81-107` |
| [`startReview`](workspace/workspace-review.ts.md#interface-startReview) | function | ×1 | ×1 | Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`… | `packages/agent-factory/src/workspace/workspace-review.ts:61-97` |
| [`storeChangelog`](workspace/workspaces.ts.md#interface-storeChangelog) | function | ×1 | ×1 | Stores who words the workspace's landing: the changelog entry `text`, `thread` to ask for what is not written yet. Each… | `packages/agent-factory/src/workspace/workspaces.ts:378-389` |
| [`storeCommitMessage`](workspace/workspaces.ts.md#interface-storeCommitMessage) | function | ×1 | ×1 | Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended. | `packages/agent-factory/src/workspace/workspaces.ts:363-372` |
| [`syncAtStep`](workspace/workspace-sync.ts.md#interface-syncAtStep) | function | ×1 | ×1 | The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone… | `packages/agent-factory/src/workspace/workspace-sync.ts:87-101` |
| [`syncWorkspace`](workspace/workspace-sync.ts.md#interface-syncWorkspace) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-sync.ts:52-60` |
| [`updateWorkspace`](workspace/workspaces.ts.md#interface-updateWorkspace) | function | ×1 | ×1 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspaces.ts:156-158` |
| [`workspaceCentral`](workspace/workspaces.ts.md#interface-workspaceCentral) | constant | ×1 | ×1 | The workspace's central branch as the shared code of `central/` takes it. | `packages/agent-factory/src/workspace/workspaces.ts:92` |
| [`workspaceOfRoot`](workspace/workspace-turns.ts.md#interface-workspaceOfRoot) | function | ×1 | ×2 | The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none. A… | `packages/agent-factory/src/workspace/workspace-turns.ts:23-29` |
| [`workspaceTargets`](workspace/workspaces.ts.md#interface-workspaceTargets) | function | ×1 | ×1 | The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked… | `packages/agent-factory/src/workspace/workspaces.ts:203-211` |

**`workspaceView`** · `packages/agent-factory/src/workspace/workspaces.ts:161-165` · function · ×3 files · ×11 uses

```ts
export async function workspaceView(record: WorkspaceRecord): Promise<WorkspaceView>
```

The published view: `base` and `behind` from git, `cost` the sum of `costs`, `repo` the primary checkout as `repos.list` names it.

**`findWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:126-128` · function · ×2 files · ×7 uses

```ts
export async function findWorkspace(id: string): Promise<WorkspaceRecord>
```

By id or a unique prefix; `not_found` else.

**`listWorkspaces`** · `packages/agent-factory/src/workspace/workspaces.ts:131-136` · function · ×2 files · ×2 uses

```ts
export async function listWorkspaces(filter: { repo?: string; owner?: string } = {}): Promise<WorkspaceRecord[]>
```

The workspaces that hold a worktree, oldest first; `repo` a primary checkout.

**`openWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:237-269` · function · ×2 files · ×2 uses

```ts
export async function openWorkspace(input: { repo: string; title: string; owner?: string; target?: string; from?: string }): Promise<WorkspaceRecord>
```

A new workspace in state `open`; `repo` a primary checkout registered with `repos.add`, `target` the branch it forks from and lands on.
`from`, a released workspace, is gone on with: see `continuedBranch`.

**`resumeWorkspaceJob`** · `packages/agent-factory/src/workspace/workspace-land.ts:121-125` · function · ×2 files · ×3 uses

```ts
export async function resumeWorkspaceJob(record: WorkspaceRecord, env: RunnerEnv): Promise<void>
```

Starts the interrupted job of a `landing` or `reviewing` record again; nothing for any other, nor for a sandbox.

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspaces.ts:38-72` · interface · ×1 files · ×1 uses

```ts
export interface WorkspaceRecord
```

**`announceSession`** · `packages/agent-factory/src/workspace/workspace-turns.ts:32-34` · function · ×1 files · ×2 uses

```ts
export async function announceSession(record: WorkspaceRecord): Promise<void>
```

From now on the sessions working in the workspace announce their turns.

**`beginTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:37-44` · function · ×1 files · ×1 uses

```ts
export async function beginTurn(id: string, session: string): Promise<void>
```

Marks `session`'s turn as running, once no sync runs; `refused` from the workspace's landing on until that failed.

**`catchUp`** · `packages/agent-factory/src/workspace/workspace-sync.ts:69-72` · function · ×1 files · ×1 uses

```ts
export async function catchUp(id: string, env: RunnerEnv): Promise<void>
```

Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by.

**`endTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:46-48` · function · ×1 files · ×1 uses

```ts
export async function endTurn(id: string, session: string): Promise<void>
```

**`releaseWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:302-308` · function · ×1 files · ×1 uses

```ts
export async function releaseWorkspace(id: string): Promise<WorkspaceRecord>
```

Frees the workspace's slot; its open work committed onto its branch first. The branch stays while it holds commits its
target lacks. Idempotent; refused while it lands, `busy` while an agent's turn runs in it.
Under the record's lock: no land and no turn starts meanwhile.

**`renameCentralBranch`** · `packages/agent-factory/src/workspace/workspaces.ts:345-360` · function · ×1 files · ×1 uses

```ts
export async function renameCentralBranch(id: string, branch: string): Promise<WorkspaceRecord>
```

Renames the workspace's central branch (`git branch -m`: its worktree follows). Refused while it lands or is reviewed (both
jobs read the branch), once it ended, for a name git refuses and for a branch that exists. Under the record's lock.

**`startLand`** · `packages/agent-factory/src/workspace/workspace-land.ts:81-107` · function · ×1 files · ×1 uses

```ts
export async function startLand(id: string, env: RunnerEnv, { skipsGates = false } = {}): Promise<WorkspaceRecord>
```

Puts the workspace in state `landing` at once and starts its land job; `busy` while an agent's turn runs in it.

**`startReview`** · `packages/agent-factory/src/workspace/workspace-review.ts:61-97` · function · ×1 files · ×1 uses

```ts
export async function startReview(id: string, brief: string | undefined, env: RunnerEnv): Promise<WorkspaceRecord>
```

Puts the workspace in state `reviewing` with its review running at once and starts the review job; a blank `brief`
counts as none. Answers the open workspace as it is while its approval still holds.

**`storeChangelog`** · `packages/agent-factory/src/workspace/workspaces.ts:378-389` · function · ×1 files · ×1 uses

```ts
export async function storeChangelog(id: string, { text, thread }: { text?: string; thread?: string }): Promise<WorkspaceRecord>
```

Stores who words the workspace's landing: the changelog entry `text`, `thread` to ask for what is not written yet. Each
replaces an earlier one. Refused while it lands and once it ended.

**`storeCommitMessage`** · `packages/agent-factory/src/workspace/workspaces.ts:363-372` · function · ×1 files · ×1 uses

```ts
export async function storeCommitMessage(id: string, message: string): Promise<WorkspaceRecord>
```

Stores the message the workspace's landing commits, replacing an earlier one. Refused while it lands and once it ended.

**`syncAtStep`** · `packages/agent-factory/src/workspace/workspace-sync.ts:87-101` · function · ×1 files · ×1 uses

```ts
export async function syncAtStep(id: string, session: string, env: RunnerEnv): Promise<StepSync | null>
```

The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone
while another session of the same worktree is in a turn (its tool may run) and while the index holds staged changes:
a sync resets it, and the agent's next step may commit them.

**`syncWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:52-60` · function · ×1 files · ×1 uses

```ts
export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync>
```

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspaces.ts:156-158` · function · ×1 files · ×1 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.

**`workspaceCentral`** · `packages/agent-factory/src/workspace/workspaces.ts:92` · constant · ×1 files · ×1 uses

```ts
export const workspaceCentral
```

The workspace's central branch as the shared code of `central/` takes it.

**`workspaceOfRoot`** · `packages/agent-factory/src/workspace/workspace-turns.ts:23-29` · function · ×1 files · ×2 uses

```ts
export async function workspaceOfRoot(root: string): Promise<WorkspaceRecord | undefined>
```

The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none.
A release cut short after the unpin leaves a record on a slot another workspace then gets: one that has not landed comes
first, and among those the one the slot is pinned to.

**`workspaceTargets`** · `packages/agent-factory/src/workspace/workspaces.ts:203-211` · function · ×1 files · ×1 uses

```ts
export async function workspaceTargets(repo: string): Promise<WorkspaceTargets>
```

The local branches of `repo` that hold a `factory.yaml`, the last committed first, without those a pi-slot has checked
out: they belong to a running task or workspace. `current` is the primary checkout's branch, else the default branch.
