# `src/frontend/features/threads/useResource.ts`

Thread-feature hook that subscribes to a client Resource and loads it on mount, returning value and first-load error.

useResource(resource) -> {value, error}: always loads on mount (no label, no enabled flag, no startup-read banner), aborts on unmount, keeps the error string of a failed load (not shown when aborted) and clears it on success. Has its own messageOf copy of the error-to-string conversion.

Consumes:
- Resource from @/lib/client

Provides:
- useResource(resource): {value, error}

Facts:
- Importers: threads/threadLists.ts, threadUsage.ts, threadWorkspace.ts, threadSessions.ts, pi/usePiSidebar.tsx, mobile/canvas/CanvasList.tsx, mobile/chat/ChatConversation.tsx, mobile/workbench/WorkbenchList.tsx
- No test mocks it

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/canvas/CanvasList.tsx`](../mobile/canvas/CanvasList.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/workbench/WorkbenchList.tsx`](../mobile/workbench/WorkbenchList.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/threads/threadLists.ts`](threadLists.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](threadSessions.ts.md)
- [`src/frontend/features/threads/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](threadWorkspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useResource`](#interface-useResource) | function | ×8 | ×14 | `resource`'s value while mounted, loaded on mount; `error` is the first load's failure. | `src/frontend/features/threads/useResource.ts:10-22` |

<a id="interface-useResource"></a>

**`useResource`** · `src/frontend/features/threads/useResource.ts:10-22` · function · ×8 files · ×14 uses

```ts
export function useResource<T>(resource: Resource<T>): { value: T | undefined; error: string | null }
```

`resource`'s value while mounted, loaded on mount; `error` is the first load's failure.
