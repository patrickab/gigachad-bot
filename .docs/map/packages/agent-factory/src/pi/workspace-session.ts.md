# `packages/agent-factory/src/pi/workspace-session.ts`

Hooks of a Pi session in a factory workspace: syncs its worktree and keeps runs out while it lands

A workspace is a long-lived worktree in which an agent works outside the factory's tasks, while other work keeps landing on the target branch. This module merges that branch in at safe moments and tells the agent when it must resolve a conflict or when files its work touches changed. While a turn runs it holds a lock, so no sync, landing or release from outside changes files under the agent's tools. A run that starts while the workspace lands is ended, because its files would be merged and deleted under it.

Consumes:
- The workspace whose root is the session's directory, if there is one
- The workspace sync and turn lock, shared with syncs started from outside the session

Provides:
- The hooks the extension runs beside the supervisor's; without a workspace they do nothing

Invariants:
- The turn lock is held from the run's start until Pi settled
- During a run it syncs only at the end of a completed step, when no tool runs
- A run whose turn lock is refused is aborted before its first model request and holds no lock

State:
- In memory: the workspace and session whose turn lock is held

Facts:
- Every session start in a linked worktree loads the turn lock code, so that stays light; the sync code loads most of the factory and is imported only once a session holding a turn lock completes a step or comes to rest
- The turn lock code is imported only when the session's directory has a `.git` file, as a linked worktree does; elsewhere it is taken as no workspace without reading the records
- A conflict carries the run on so the agent resolves it; other news does so only when the step had tool results
- An aborted step syncs nothing, so a session that comes to rest catches up through a detached runner, which settling does not wait for
- Any failure but a refused turn is only logged and leaves the turn as it is
- The directory is resolved to its real path before the lookup of its workspace
- Pi awaits the `agent_start` handler before the first request, so an abort there comes before any tool call

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/session-messages.ts`](session-messages.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](../workspace/workspace-turns.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/workspace-turn-extension.ts`](workspace-turn-extension.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createWorkspaceSession`](#interface-createWorkspaceSession) | function | ×2 | ×2 |  | `packages/agent-factory/src/pi/workspace-session.ts:47-106` |
| [`WorkspaceSession`](#interface-WorkspaceSession) | interface | ×0 | ×0 |  | `packages/agent-factory/src/pi/workspace-session.ts:21-27` |

<a id="interface-createWorkspaceSession"></a>

**`createWorkspaceSession`** · `packages/agent-factory/src/pi/workspace-session.ts:47-106` · function · ×2 files · ×2 uses

```ts
export function createWorkspaceSession(): WorkspaceSession
```

<a id="interface-WorkspaceSession"></a>

**`WorkspaceSession`** · `packages/agent-factory/src/pi/workspace-session.ts:21-27` · interface · ×0 files · ×0 uses

```ts
export interface WorkspaceSession
```
