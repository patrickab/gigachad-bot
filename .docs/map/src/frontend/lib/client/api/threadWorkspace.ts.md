# `src/frontend/lib/client/api/threadWorkspace.ts`

Backend calls to review, land, rename, preview and diff the code workspace of an agent thread.

A thread's workspace is its own git worktree, managed by the agent factory, where the agent changes code until it lands on the target branch.

Consumes:
- The workspace routes below `/api/threads/{thread_id}`

Provides:
- Every call but the diff answers the thread's whole workspace state, ready to replace the caller's

Facts:
- Review, land, rename and diff of a thread without a workspace are refused with 409, while reading its state or selecting its preview answers a null workspace; the factory's own refusals carry its code and message
- Reading the state never starts a preview, selecting it does while the workspace is open
- The diff includes uncommitted changes and has the shape of a factory task's diff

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
| [`readThreadWorkspaceDiff`](#interface-readThreadWorkspaceDiff) | function | ×2 | ×2 | The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started. | `src/frontend/lib/client/api/threadWorkspace.ts:57-59` |
| [`retryThreadWorkspace`](#interface-retryThreadWorkspace) | function | ×2 | ×2 | Merge the workspace again after a failed merge, checks included. | `src/frontend/lib/client/api/threadWorkspace.ts:32-34` |
| [`keepThreadPreview`](#interface-keepThreadPreview) | function | ×1 | ×1 | Count the running preview as used, so the backend does not stop it as idle; starts nothing. | `src/frontend/lib/client/api/threadWorkspace.ts:47-49` |
| [`landThreadWorkspace`](#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:27-29` |
| [`readSubagentThreads`](#interface-readSubagentThreads) | function | ×1 | ×1 | The ids of the user's threads whose background subagents still work, also while the thread itself is idle. | `src/frontend/lib/client/api/threadWorkspace.ts:18-20` |
| [`readThreadWorkspace`](#interface-readThreadWorkspace) | function | ×1 | ×1 | The thread's workspace and its preview's status; never starts a preview. | `src/frontend/lib/client/api/threadWorkspace.ts:8-10` |
| [`readUnmergedThreads`](#interface-readUnmergedThreads) | function | ×1 | ×1 | The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included. | `src/frontend/lib/client/api/threadWorkspace.ts:13-15` |
| [`renameThreadWorkspace`](#interface-renameThreadWorkspace) | function | ×1 | ×1 | Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or… | `src/frontend/lib/client/api/threadWorkspace.ts:37-39` |
| [`reviewThreadWorkspace`](#interface-reviewThreadWorkspace) | function | ×1 | ×1 |  | `src/frontend/lib/client/api/threadWorkspace.ts:22-24` |
| [`selectThreadPreview`](#interface-selectThreadPreview) | function | ×1 | ×1 | Start the preview of the thread's workspace because the user opens it. | `src/frontend/lib/client/api/threadWorkspace.ts:42-44` |
| [`stopThreadPreview`](#interface-stopThreadPreview) | function | ×1 | ×1 | Stop the preview until the user or the agent opens it again. | `src/frontend/lib/client/api/threadWorkspace.ts:52-54` |

<a id="interface-readThreadWorkspaceDiff"></a>

**`readThreadWorkspaceDiff`** · `src/frontend/lib/client/api/threadWorkspace.ts:57-59` · function · ×2 files · ×2 uses

```ts
export function readThreadWorkspaceDiff(threadId: ThreadId, since: DiffStart = "target"): Promise<BranchChanges>
```

The workspace's code changes, uncommitted ones included, against where its branch left the target or the thread started.

<a id="interface-retryThreadWorkspace"></a>

**`retryThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:32-34` · function · ×2 files · ×2 uses

```ts
export function retryThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Merge the workspace again after a failed merge, checks included.

<a id="interface-keepThreadPreview"></a>

**`keepThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:47-49` · function · ×1 files · ×1 uses

```ts
export function keepThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Count the running preview as used, so the backend does not stop it as idle; starts nothing.

<a id="interface-landThreadWorkspace"></a>

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:27-29` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

<a id="interface-readSubagentThreads"></a>

**`readSubagentThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:18-20` · function · ×1 files · ×1 uses

```ts
export function readSubagentThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose background subagents still work, also while the thread itself is idle.

<a id="interface-readThreadWorkspace"></a>

**`readThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState>
```

The thread's workspace and its preview's status; never starts a preview.

<a id="interface-readUnmergedThreads"></a>

**`readUnmergedThreads`** · `src/frontend/lib/client/api/threadWorkspace.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function readUnmergedThreads(signal?: AbortSignal): Promise<ThreadId[]>
```

The ids of the user's threads whose workspace holds work not merged yet, a released one's branch included.

<a id="interface-renameThreadWorkspace"></a>

**`renameThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function renameThreadWorkspace(threadId: ThreadId, branch: string): Promise<ThreadWorkspaceState>
```

Rename the branch of the thread's workspace; the factory refuses a taken or invalid name and a workspace that lands or is reviewed.

<a id="interface-reviewThreadWorkspace"></a>

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

<a id="interface-selectThreadPreview"></a>

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's workspace because the user opens it.

<a id="interface-stopThreadPreview"></a>

**`stopThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:52-54` · function · ×1 files · ×1 uses

```ts
export function stopThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Stop the preview until the user or the agent opens it again.
