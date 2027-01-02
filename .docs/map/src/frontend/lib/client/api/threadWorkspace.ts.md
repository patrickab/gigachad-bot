# `src/frontend/lib/client/api/threadWorkspace.ts`

Backend calls for a thread's code workspace and preview, its subagents, and the lists of threads with such work.

A thread's workspace is its own git worktree, managed by the agent factory, where the agent changes code until it lands on the target branch.

Consumes:
- The workspace and subagent routes below `/api/threads/{thread_id}`, and `/api/threads/workspaces`, `/api/threads/unmerged` and `/api/threads/subagents`
- The generated API types for the answer of the batch read

Provides:
- The calls on one thread's workspace and preview answer the whole workspace state, ready to replace the caller's; the diff answers code changes
- A batch read that answers only the states differing from the versions the caller names
- The thread ids with unmerged work, of all or of one named thread, and with working subagents, one thread's subagents and a subagent's report

Facts:
- Reading the state never starts a preview, selecting it does
- Selecting with `hasFreshData` restarts the preview on a new copy of the development data, which drops what was entered in it
- The batch read is a POST that only reads, so it is repeated after the backend was unreachable
- The diff includes uncommitted changes

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../domain/files.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readThreadWorkspaceDiff`](#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started. | `src/frontend/lib/client/api/threadWorkspace.ts:81-83` |
| [`retryThreadWorkspace`](#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:55-57` |
| [`ThreadWorkspaceChanges`](#interface-ThreadWorkspaceChanges) | type | ×1 | ×1 | The states that differ from the held ones, why a thread could not be read, and the threads to read one by one. | `src/frontend/lib/client/api/threadWorkspace.ts:9` |
| [`keepThreadPreview`](#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:71-73` |
| [`landThreadWorkspace`](#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:50-52` |
| [`readSubagentReport`](#interface-readSubagentReport) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:40-43` |
| [`readSubagentThreads`](#interface-readSubagentThreads) | function | ×1 | ×1 | The ids of the user's threads whose background subagents still work, also while the thread itself is idle. | `src/frontend/lib/client/api/threadWorkspace.ts:31-33` |
| [`readThreadSubagents`](#interface-readThreadSubagents) | function | ×1 | ×1 | The subagents the thread started, oldest first, ended ones included. | `src/frontend/lib/client/api/threadWorkspace.ts:36-38` |
| [`readThreadWorkspace`](#interface-readThreadWorkspace) | function | ×1 | ×3 | The thread's workspace and its preview's status; never starts a preview. | `src/frontend/lib/client/api/threadWorkspace.ts:14-16` |
| [`readThreadWorkspaceChanges`](#interface-readThreadWorkspaceChanges) | function | ×1 | ×1 | Read the workspaces of many threads; `versions` names by thread the version of the state the caller holds, null for an… | `src/frontend/lib/client/api/threadWorkspace.ts:19-23` |
| [`readUnmergedThreads`](#interface-readUnmergedThreads) | function | ×1 | ×2 | The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included; `threadId`… | `src/frontend/lib/client/api/threadWorkspace.ts:26-28` |
| [`renameThreadWorkspace`](#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:60-62` |
| [`reviewThreadWorkspace`](#interface-reviewThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:45-47` |
| [`selectThreadPreview`](#interface-selectThreadPreview) | function | ×1 | ×2 | Start the preview of the thread's workspace because the user opens it; `hasFreshData` restarts it on a new copy of the… | `src/frontend/lib/client/api/threadWorkspace.ts:65-68` |
| [`stopThreadPreview`](#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:76-78` |

<a id="interface-readThreadWorkspaceDiff"></a>

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:81-83` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started.

<a id="interface-retryThreadWorkspace"></a>

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:55-57` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

<a id="interface-ThreadWorkspaceChanges"></a>

**`ThreadWorkspaceChanges`** · `src/frontend/lib/client/api/threadWorkspace.ts:9` · type · ×1 files · ×1 uses

```ts
export type ThreadWorkspaceChanges
```

The states that differ from the held ones, why a thread could not be read, and the threads to read one by one.

<a id="interface-keepThreadPreview"></a>

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:71-73` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

<a id="interface-landThreadWorkspace"></a>

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

<a id="interface-readSubagentReport"></a>

**`readSubagentReport`** · `src/frontend/lib/client/api/threadWorkspace.ts:40-43` · function · ×1 files · ×1 uses

```ts
export function readSubagentReport(threadId: ThreadId, subagentId: string, signal?: AbortSignal): Promise<SubagentReport>
```

<a id="interface-readSubagentThreads"></a>

**`readSubagentThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function readSubagentThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose background subagents still work, also while the thread itself is idle.

<a id="interface-readThreadSubagents"></a>

**`readThreadSubagents`** · `src/frontend/lib/client/api/threadWorkspace.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function readThreadSubagents(threadId: ThreadId, signal?: AbortSignal): Promise<Subagent[]>
```

The subagents the thread started, oldest first, ended ones included.

<a id="interface-readThreadWorkspace"></a>

**`readThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:14-16` · function · ×1 files · ×3 uses

```ts
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState>
```

The thread's workspace and its preview's status; never starts a preview.

<a id="interface-readThreadWorkspaceChanges"></a>

**`readThreadWorkspaceChanges`** · `src/frontend/lib/client/api/threadWorkspace.ts:19-23` · function · ×1 files · ×1 uses

```ts
export function readThreadWorkspaceChanges(versions: Record<ThreadId, string | null>, signal?: AbortSignal): Promise<ThreadWorkspaceChanges>
```

Read the workspaces of many threads; `versions` names by thread the version of the state the caller holds, null for an unknown one.

<a id="interface-readUnmergedThreads"></a>

**`readUnmergedThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:26-28` · function · ×1 files · ×2 uses

```ts
export function readUnmergedThreads(signal?: AbortSignal, threadId?: ThreadId): Promise<ThreadId[]>
```

The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included; `threadId` asks for that one alone.

<a id="interface-renameThreadWorkspace"></a>

**`renameThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:60-62` · function · ×1 files · ×1 uses

```ts
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState>
```

Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed.

<a id="interface-reviewThreadWorkspace"></a>

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:45-47` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

<a id="interface-selectThreadPreview"></a>

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:65-68` · function · ×1 files · ×2 uses

```ts
export function selectThreadPreview(threadId: ThreadId, hasFreshData = false): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's workspace because the user opens it; `hasFreshData` restarts it on a new copy of the development data.

<a id="interface-stopThreadPreview"></a>

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:76-78` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.
