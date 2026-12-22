# `src/frontend/lib/client/api/threadWorkspace.ts`

A thread's factory workspace and its live preview (`backend/routes/thread_workspace.py`, contract thread-workspaces).

## Directory

- [`src/frontend/lib/client/api/`](../api.md)

## Imports

- [`src/frontend/lib/client/http/request.ts`](../http/request.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/api/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`landThreadWorkspace`](#interface-landThreadWorkspace) | function | ×1 | ×1 | Land the thread's workspace on its target branch. | `src/frontend/lib/client/api/threadWorkspace.ts:18-20` |
| [`readThreadWorkspace`](#interface-readThreadWorkspace) | function | ×1 | ×1 | The thread's workspace and its preview's status; never starts a preview. | `src/frontend/lib/client/api/threadWorkspace.ts:8-10` |
| [`reviewThreadWorkspace`](#interface-reviewThreadWorkspace) | function | ×1 | ×1 | Start the review of the thread's workspace. | `src/frontend/lib/client/api/threadWorkspace.ts:13-15` |
| [`selectThreadPreview`](#interface-selectThreadPreview) | function | ×1 | ×1 | Start the preview of the thread's open workspace, as a tab coming to the front does. | `src/frontend/lib/client/api/threadWorkspace.ts:23-25` |

<a id="interface-landThreadWorkspace"></a>

**`landThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:18-20` · function · ×1 files · ×1 uses

```ts
export function landThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Land the thread's workspace on its target branch.

<a id="interface-readThreadWorkspace"></a>

**`readThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function readThreadWorkspace(threadId: ThreadId, signal?: AbortSignal): Promise<ThreadWorkspaceState>
```

The thread's workspace and its preview's status; never starts a preview.

<a id="interface-reviewThreadWorkspace"></a>

**`reviewThreadWorkspace`** · `src/frontend/lib/client/api/threadWorkspace.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function reviewThreadWorkspace(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the review of the thread's workspace.

<a id="interface-selectThreadPreview"></a>

**`selectThreadPreview`** · `src/frontend/lib/client/api/threadWorkspace.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function selectThreadPreview(threadId: ThreadId): Promise<ThreadWorkspaceState>
```

Start the preview of the thread's open workspace, as a tab coming to the front does.
