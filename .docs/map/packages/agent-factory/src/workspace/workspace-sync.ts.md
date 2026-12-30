# `packages/agent-factory/src/workspace/workspace-sync.ts`

Merges new commits of the target branch into a workspace's worktree without disturbing a running agent.

A long-lived worktree falls behind the branch it will land on; this keeps it current and reports conflicts early. It runs when the target moved and all agents of the workspace rest, between two steps of a running agent turn, or when the host asks. During a turn it returns a text that tells the agent about conflicts and about merged changes in files it works on.

Consumes:
- The gate state of the target's tip, for a sync at a step or asked for by the host: only a green tip is merged, and a missing proof is started except from a sandbox
- The commit a run of a moved target hands in, merged as it is because the run judged it; without one the workspace judges its target's tip itself
- The announced turns of the workspace's agent sessions, to know whether a tool may be running

Provides:
- The sync's answer: number of merged commits, new base, conflict and reinstalled packages
- The recorded conflict of the workspace, which decides between the states `open` and `conflict`
- The hooks by which the run of a moved target finds and syncs resting workspaces
- A catch-up for a workspace that came to rest behind its target

Invariants:
- No file changes under a running tool of a session that announces its turns: a sync from outside does nothing while any such session is in a turn, one at a step does nothing while another is. A sync the host asks for does not see an agent that announces none
- The whole sync holds the record's lock, so no landing or release starts during the merge
- While the worktree holds conflict markers no further commit is merged: resolving the older text would drop the newer change
- A conflict with a tip that may not be merged yet is told to nobody

State:
- The record keeps the conflict's files, the commit it was found with, the files the agent was told and every file it held so far

Facts:
- The conflict text tells the agent to merge with git's replace refs set (`GIT_REPLACE_REF_BASE=refs/factory/landed/`): a plain `git merge` in its shell reports conflicts the factory's merge does not have
- A target whose history was rewritten shares no commit with the branch, and syncing it is refused
- A run whose start tip is not green still calls in without a commit: a conflict resolved meanwhile is cleared then
- At a step nothing is synced while the index holds staged changes: the sync resets the index and the next step may commit them
- Only a workspace whose sessions announce their turns is synced automatically
- A conflict may exist without markers: then the branch's own commits conflict with the target and nothing was merged
- Packages are refreshed after every sync even without a merge, because the agent may have edited a lockfile
- At a step the record already says the agent was told, so later failures are logged instead of thrown to keep the text from getting lost
- With a deleted target branch the sync answers with an empty base instead of failing

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/sync-facts.ts`](../plan/sync-facts.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](../pi/workspace-session.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`catchUp`](#interface-catchUp) | function | ×1 | ×1 | Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by. | `packages/agent-factory/src/workspace/workspace-sync.ts:72-75` |
| [`syncWorkspace`](#interface-syncWorkspace) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-sync.ts:51-60` |
| [`syncedWorkspaces`](#interface-syncedWorkspaces) | constant | ×1 | ×1 | The hooks of the workspaces; whether an agent works in one now is only known under its record's lock. | `packages/agent-factory/src/workspace/workspace-sync.ts:35-38` |
| [`StepSync`](#interface-StepSync) | interface | ×0 | ×0 | What a sync between two steps tells the agent; a conflict must be resolved, the rest is for information. | `packages/agent-factory/src/workspace/workspace-sync.ts:46-49` |
| [`syncAtStep`](#interface-syncAtStep) | function | ×0 | ×0 | The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone… | `packages/agent-factory/src/workspace/workspace-sync.ts:91-106` |

<a id="interface-catchUp"></a>

**`catchUp`** · `packages/agent-factory/src/workspace/workspace-sync.ts:72-75` · function · ×1 files · ×1 uses

```ts
export async function catchUp(id: string, env: RunnerEnv): Promise<void>
```

Starts the sync of a workspace that came to rest behind its target: a move while it was busy passed it by.

<a id="interface-syncWorkspace"></a>

**`syncWorkspace`** · `packages/agent-factory/src/workspace/workspace-sync.ts:51-60` · function · ×1 files · ×1 uses

```ts
export async function syncWorkspace(id: string, env: RunnerEnv): Promise<WorkspaceSync>
```

<a id="interface-syncedWorkspaces"></a>

**`syncedWorkspaces`** · `packages/agent-factory/src/workspace/workspace-sync.ts:35-38` · constant · ×1 files · ×1 uses

```ts
export const syncedWorkspaces: SyncHooks
```

The hooks of the workspaces; whether an agent works in one now is only known under its record's lock.

<a id="interface-StepSync"></a>

**`StepSync`** · `packages/agent-factory/src/workspace/workspace-sync.ts:46-49` · interface · ×0 files · ×0 uses

```ts
export interface StepSync
```

What a sync between two steps tells the agent; a conflict must be resolved, the rest is for information.

<a id="interface-syncAtStep"></a>

**`syncAtStep`** · `packages/agent-factory/src/workspace/workspace-sync.ts:91-106` · function · ×0 files · ×0 uses

```ts
export async function syncAtStep(id: string, session: string, env: RunnerEnv): Promise<StepSync | null>
```

The sync between two steps of `session`'s running turn; what its agent must read of it, null when nothing. Left alone
while another session of the same worktree is in a turn (its tool may run) and while the index holds staged changes:
a sync resets it, and the agent's next step may commit them.
