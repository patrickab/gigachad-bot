# `packages/agent-factory/src/workspace/workspace-records.ts`

The records of the workspaces on disk and where their locks lie: read all or one, change one under its lock.

## Directory

- [`packages/agent-factory/src/workspace/`](../workspace.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/workspace-turns.ts`](workspace-turns.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceRecord`](#interface-WorkspaceRecord) | interface | ×7 | ×70 |  | `packages/agent-factory/src/workspace/workspace-records.ts:16-53` |
| [`updateWorkspace`](#interface-updateWorkspace) | function | ×6 | ×11 | `change` applied to the record `id` (exact) under its lock, and written. | `packages/agent-factory/src/workspace/workspace-records.ts:95-97` |
| [`withWorkspace`](#interface-withWorkspace) | function | ×4 | ×8 | `act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record. | `packages/agent-factory/src/workspace/workspace-records.ts:83-92` |
| [`FullRun`](#interface-FullRun) | type | ×2 | ×5 |  | `packages/agent-factory/src/workspace/workspace-records.ts:14` |
| [`readRecord`](#interface-readRecord) | function | ×2 | ×2 | The record `id` (exact) as it is now. | `packages/agent-factory/src/workspace/workspace-records.ts:63-65` |
| [`turnLockPath`](#interface-turnLockPath) | constant | ×2 | ×3 |  | `packages/agent-factory/src/workspace/workspace-records.ts:60` |
| [`turnsDir`](#interface-turnsDir) | constant | ×2 | ×3 | Holds one lock per session whose turn runs in the workspace. | `packages/agent-factory/src/workspace/workspace-records.ts:59` |
| [`workspacesDir`](#interface-workspacesDir) | constant | ×2 | ×3 |  | `packages/agent-factory/src/workspace/workspace-records.ts:55` |
| [`listFolderHolders`](#interface-listFolderHolders) | function | ×1 | ×1 | The workspaces whose folder is not freed: the unended ones and a landed one until its release. | `packages/agent-factory/src/workspace/workspace-records.ts:78-80` |
| [`readAllRecords`](#interface-readAllRecords) | function | ×1 | ×2 |  | `packages/agent-factory/src/workspace/workspace-records.ts:72-75` |
| [`recordPath`](#interface-recordPath) | constant | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-records.ts:56` |
| [`withRecordLock`](#interface-withRecordLock) | function | ×1 | ×1 |  | `packages/agent-factory/src/workspace/workspace-records.ts:67-70` |

<a id="interface-WorkspaceRecord"></a>

**`WorkspaceRecord`** · `packages/agent-factory/src/workspace/workspace-records.ts:16-53` · interface · ×7 files · ×70 uses

```ts
export interface WorkspaceRecord
```

<a id="interface-updateWorkspace"></a>

**`updateWorkspace`** · `packages/agent-factory/src/workspace/workspace-records.ts:95-97` · function · ×6 files · ×11 uses

```ts
export function updateWorkspace(id: string, change: (record: WorkspaceRecord) => WorkspaceRecord): Promise<WorkspaceRecord>
```

`change` applied to the record `id` (exact) under its lock, and written.

<a id="interface-withWorkspace"></a>

**`withWorkspace`** · `packages/agent-factory/src/workspace/workspace-records.ts:83-92` · function · ×4 files · ×8 uses

```ts
export async function withWorkspace<T>(
  id: string,
  act: (record: WorkspaceRecord, save: (changed: WorkspaceRecord) => Promise<WorkspaceRecord>) => Promise<T>,
): Promise<T>
```

`act` on the record `id` (exact), read under its lock that is held until `act` ends; `save` writes a changed record.

<a id="interface-FullRun"></a>

**`FullRun`** · `packages/agent-factory/src/workspace/workspace-records.ts:14` · type · ×2 files · ×5 uses

```ts
export type FullRun
```

<a id="interface-readRecord"></a>

**`readRecord`** · `packages/agent-factory/src/workspace/workspace-records.ts:63-65` · function · ×2 files · ×2 uses

```ts
export async function readRecord(id: string): Promise<WorkspaceRecord>
```

The record `id` (exact) as it is now.

<a id="interface-turnLockPath"></a>

**`turnLockPath`** · `packages/agent-factory/src/workspace/workspace-records.ts:60` · constant · ×2 files · ×3 uses

```ts
export const turnLockPath
```

<a id="interface-turnsDir"></a>

**`turnsDir`** · `packages/agent-factory/src/workspace/workspace-records.ts:59` · constant · ×2 files · ×3 uses

```ts
export const turnsDir
```

Holds one lock per session whose turn runs in the workspace.

<a id="interface-workspacesDir"></a>

**`workspacesDir`** · `packages/agent-factory/src/workspace/workspace-records.ts:55` · constant · ×2 files · ×3 uses

```ts
export const workspacesDir
```

<a id="interface-listFolderHolders"></a>

**`listFolderHolders`** · `packages/agent-factory/src/workspace/workspace-records.ts:78-80` · function · ×1 files · ×1 uses

```ts
export async function listFolderHolders(): Promise<WorkspaceRecord[]>
```

The workspaces whose folder is not freed: the unended ones and a landed one until its release.

<a id="interface-readAllRecords"></a>

**`readAllRecords`** · `packages/agent-factory/src/workspace/workspace-records.ts:72-75` · function · ×1 files · ×2 uses

```ts
export async function readAllRecords(): Promise<WorkspaceRecord[]>
```

<a id="interface-recordPath"></a>

**`recordPath`** · `packages/agent-factory/src/workspace/workspace-records.ts:56` · constant · ×1 files · ×1 uses

```ts
export const recordPath
```

<a id="interface-withRecordLock"></a>

**`withRecordLock`** · `packages/agent-factory/src/workspace/workspace-records.ts:67-70` · function · ×1 files · ×1 uses

```ts
export async function withRecordLock<T>(id: string, act: () => Promise<T>): Promise<T>
```
