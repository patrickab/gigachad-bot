# `packages/agent-factory/src/workspace/workspace-turns.ts`

Marks which agent sessions work in a workspace right now, so no sync, landing or release interferes with them.

Agents that work in a workspace run outside the factory, which cannot see on its own whether one is busy. Each session with the factory's Pi extension therefore announces itself and holds a lock file for the length of its turn; a sync, a landing and a release check these locks through the record store before they touch the worktree.

Consumes:
- The workspace records, to find the workspace of a worktree path and to note that its sessions announce turns
- The place of the turn locks, which the record store defines because its release reads them

Provides:
- The start and end marks of a turn
- The workspace a worktree path belongs to

Invariants:
- Starting a turn takes the record's lock, which every sync holds: a turn that starts during a sync waits for its end
- A lock whose process died counts as no turn
- No turn begins from the start of a landing until the folder is freed: `refused`; after a landing that failed turns begin again

State:
- One lock file per session under `<workspace id>.turns/` beside the workspace records

Facts:
- A workspace whose agents never announced themselves is not synced by the factory on its own, because nobody could tell whether they run; a sync the host asks for still runs
- The lookup by worktree path also finds a landed workspace whose folder is not freed yet, else a run could start there unguarded
- Two records can name the same folder: a release cut short after freeing the slot leaves its path on the landed record, so the lookup prefers one that has not landed

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/workspace-session.ts`](../pi/workspace-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`announceSession`](#interface-announceSession) | function | ×1 | ×2 | From now on the sessions working in the workspace announce their turns. | `packages/agent-factory/src/workspace/workspace-turns.ts:27-29` |
| [`beginTurn`](#interface-beginTurn) | function | ×1 | ×1 | Marks `session`'s turn as running, once no sync runs; `refused` from the workspace's landing on until that failed. | `packages/agent-factory/src/workspace/workspace-turns.ts:32-39` |
| [`endTurn`](#interface-endTurn) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-turns.ts:41-43` |
| [`workspaceOfRoot`](#interface-workspaceOfRoot) | function | ×1 | ×2 | The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none. One… | `packages/agent-factory/src/workspace/workspace-turns.ts:21-24` |

<a id="interface-announceSession"></a>

**`announceSession`** · `packages/agent-factory/src/workspace/workspace-turns.ts:27-29` · function · ×1 files · ×2 uses

```ts
export async function announceSession(record: WorkspaceRecord): Promise<void>
```

From now on the sessions working in the workspace announce their turns.

<a id="interface-beginTurn"></a>

**`beginTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:32-39` · function · ×1 files · ×1 uses

```ts
export async function beginTurn(id: string, session: string): Promise<void>
```

Marks `session`'s turn as running, once no sync runs; `refused` from the workspace's landing on until that failed.

<a id="interface-endTurn"></a>

**`endTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:41-43` · function · ×1 files · ×1 uses

```ts
export async function endTurn(id: string, session: string): Promise<void>
```

<a id="interface-workspaceOfRoot"></a>

**`workspaceOfRoot`** · `packages/agent-factory/src/workspace/workspace-turns.ts:21-24` · function · ×1 files · ×2 uses

```ts
export async function workspaceOfRoot(root: string): Promise<WorkspaceRecord | undefined>
```

The workspace whose worktree is `root`, also a landed one whose folder is not freed yet; undefined when it is none.
One that has not landed comes first: a release cut short leaves a landed record on a slot another workspace then gets.
