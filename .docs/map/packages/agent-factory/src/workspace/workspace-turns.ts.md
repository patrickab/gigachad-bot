# `packages/agent-factory/src/workspace/workspace-turns.ts`

Marks which agent sessions work in a workspace right now, so no sync, landing or release interferes with them.

Agents that work in a workspace run outside the factory, which cannot see on its own whether one is busy. Each session therefore announces itself and holds a lock file for the length of its turn; a sync, a landing and a release check these locks through the record store before they touch the worktree.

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
- A workspace whose agents never announced themselves is not synced from outside, because nobody could tell whether they run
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
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](workspace-sync.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`announceSession`](#interface-announceSession) | function | ×1 | ×2 | From now on the sessions working in the workspace announce their turns. | `packages/agent-factory/src/workspace/workspace-turns.ts:24-26` |
| [`beginTurn`](#interface-beginTurn) | function | ×1 | ×1 | Marks `session`'s turn as running, once no sync runs. | `packages/agent-factory/src/workspace/workspace-turns.ts:29-34` |
| [`endTurn`](#interface-endTurn) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-turns.ts:36-38` |
| [`isTurnRunning`](#interface-isTurnRunning) | function | ×1 | ×3 | Whether a session other than `session` (null: any) is in a turn; read under the record's lock. | `packages/agent-factory/src/workspace/workspace-turns.ts:41-46` |
| [`workspaceOfRoot`](#interface-workspaceOfRoot) | function | ×1 | ×2 | The workspace whose worktree is `root`; undefined when it is none. | `packages/agent-factory/src/workspace/workspace-turns.ts:19-21` |

<a id="interface-announceSession"></a>

**`announceSession`** · `packages/agent-factory/src/workspace/workspace-turns.ts:24-26` · function · ×1 files · ×2 uses

```ts
export async function announceSession(record: WorkspaceRecord): Promise<void>
```

From now on the sessions working in the workspace announce their turns.

<a id="interface-beginTurn"></a>

**`beginTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:29-34` · function · ×1 files · ×1 uses

```ts
export async function beginTurn(id: string, session: string): Promise<void>
```

Marks `session`'s turn as running, once no sync runs.

<a id="interface-endTurn"></a>

**`endTurn`** · `packages/agent-factory/src/workspace/workspace-turns.ts:36-38` · function · ×1 files · ×1 uses

```ts
export async function endTurn(id: string, session: string): Promise<void>
```

<a id="interface-isTurnRunning"></a>

**`isTurnRunning`** · `packages/agent-factory/src/workspace/workspace-turns.ts:41-46` · function · ×1 files · ×3 uses

```ts
export async function isTurnRunning(id: string, session: string | null): Promise<boolean>
```

Whether a session other than `session` (null: any) is in a turn; read under the record's lock.

<a id="interface-workspaceOfRoot"></a>

**`workspaceOfRoot`** · `packages/agent-factory/src/workspace/workspace-turns.ts:19-21` · function · ×1 files · ×2 uses

```ts
export async function workspaceOfRoot(root: string): Promise<WorkspaceRecord | undefined>
```

The workspace whose worktree is `root`; undefined when it is none.
