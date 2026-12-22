# `src/frontend/features/threads/useResource.ts`

Subscribes a component to a `@/lib/client` resource and loads it while mounted.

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
