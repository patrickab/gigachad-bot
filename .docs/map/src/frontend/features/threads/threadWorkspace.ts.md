# `src/frontend/features/threads/threadWorkspace.ts`

React binding of a thread's workspace and preview (`@/lib/client`'s `state/threadWorkspace.ts`, contract…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadWorkspaceControls.tsx`](../pi/ThreadWorkspaceControls.tsx.md)
- [`src/frontend/features/pi/useThreadPreview.tsx`](../pi/useThreadPreview.tsx.md)
- [`src/frontend/features/pi/useThreadWorkspace.tsx`](../pi/useThreadWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useThreadWorkspaceState`](#interface-useThreadWorkspaceState) | function | ×3 | ×3 | The thread's workspace and preview, null until read (`error` says why when the first read failed). | `src/frontend/features/threads/threadWorkspace.ts:17-27` |

<a id="interface-useThreadWorkspaceState"></a>

**`useThreadWorkspaceState`** · `src/frontend/features/threads/threadWorkspace.ts:17-27` · function · ×3 files · ×3 uses

```ts
export function useThreadWorkspaceState(threadId: string): { state: ThreadWorkspaceState | null; error: string | null }
```

The thread's workspace and preview, null until read (`error` says why when the first read failed).
