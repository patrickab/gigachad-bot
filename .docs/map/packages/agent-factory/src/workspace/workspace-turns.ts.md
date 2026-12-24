# `packages/agent-factory/src/workspace/workspace-turns.ts`

Who works in a workspace right now, so that a sync never changes files under a running tool.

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
