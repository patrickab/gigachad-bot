# `src/frontend/lib/client/api/threadWorkspace.ts`

Backend calls for a thread's code workspace and preview, and the lists of threads with unmerged work or subagents.

A thread's workspace is its own git worktree, managed by the agent factory, where the agent changes code until it lands on the target branch.

Consumes:
- The workspace routes below `/api/threads/{thread_id}`, and `/api/threads/unmerged` and `/api/threads/subagents`

Provides:
- The calls on one thread's workspace and preview answer the whole workspace state, ready to replace the caller's; the diff answers code changes
- The two list calls answer thread ids only, nothing about the subagents themselves

Facts:
- Reading the state never starts a preview, selecting it does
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
| [`readThreadWorkspaceDiff`](#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started. | `src/frontend/lib/client/api/threadWorkspace.ts:69-71` |
| [`retryThreadWorkspace`](#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:44-46` |
| [`keepThreadPreview`](#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:59-61` |
| [`landThreadWorkspace`](#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:39-41` |
| [`readSubagentReport`](#interface-readSubagentReport) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:29-32` |
| [`readSubagentThreads`](#interface-readSubagentThreads) | function | ×1 | ×1 | The ids of the user's threads whose background subagents still work, also while the thread itself is idle. | `src/frontend/lib/client/api/threadWorkspace.ts:20-22` |
| [`readThreadSubagents`](#interface-readThreadSubagents) | function | ×1 | ×1 | The subagents the thread started, oldest first, ended ones included. | `src/frontend/lib/client/api/threadWorkspace.ts:25-27` |
| [`readThreadWorkspace`](#interface-readThreadWorkspace) | function | ×1 | ×1 | The thread's workspace and its preview's status; never starts a preview. | `src/frontend/lib/client/api/threadWorkspace.ts:10-12` |
| [`readUnmergedThreads`](#interface-readUnmergedThreads) | function | ×1 | ×1 | The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included. | `src/frontend/lib/client/api/threadWorkspace.ts:15-17` |
| [`renameThreadWorkspace`](#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:49-51` |
| [`reviewThreadWorkspace`](#interface-reviewThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:34-36` |
| [`selectThreadPreview`](#interface-selectThreadPreview) | function | ×1 | ×1 | Start the preview of the thread's workspace because the user opens it. | `src/frontend/lib/client/api/threadWorkspace.ts:54-56` |
| [`stopThreadPreview`](#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:64-66` |

<a id="interface-readThreadWorkspaceDiff"></a>

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:69-71` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started.

<a id="interface-retryThreadWorkspace"></a>

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:44-46` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

<a id="interface-keepThreadPreview"></a>

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:59-61` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

<a id="interface-landThreadWorkspace"></a>

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

<a id="interface-readSubagentReport"></a>

**`readSubagentReport`** · `src/frontend/lib/client/api/threadWorkspace.ts:29-32` · function · ×1 files · ×1 uses

```ts
export function readSubagentReport(threadId: ThreadId, subagentId: string, signal?: AbortSignal): Promise<SubagentReport>
```

<a id="interface-readSubagentThreads"></a>

**`readSubagentThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function readSubagentThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose background subagents still work, also while the thread itself is idle.

<a id="interface-readThreadSubagents"></a>

**`readThreadSubagents`** · `src/frontend/lib/client/api/threadWorkspace.ts:25-27` · function · ×1 files · ×1 uses

```ts
export function readThreadSubagents(threadId: ThreadId, signal?: AbortSignal): Promise<Subagent[]>
```

The subagents the thread started, oldest first, ended ones included.

<a id="interface-readThreadWorkspace"></a>

**`readThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:10-12` · function · ×1 files · ×1 uses

```ts
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState>
```

The thread's workspace and its preview's status; never starts a preview.

<a id="interface-readUnmergedThreads"></a>

**`readUnmergedThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:15-17` · function · ×1 files · ×1 uses

```ts
export function readUnmergedThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included.

<a id="interface-renameThreadWorkspace"></a>

**`renameThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState>
```

Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed.

<a id="interface-reviewThreadWorkspace"></a>

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

<a id="interface-selectThreadPreview"></a>

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:54-56` · function · ×1 files · ×1 uses

```ts
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's workspace because the user opens it.

<a id="interface-stopThreadPreview"></a>

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:64-66` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.
