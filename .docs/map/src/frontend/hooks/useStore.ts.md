# `src/frontend/hooks/useStore.ts`

React hook that subscribes a component to a small shared store, or to one part of its value

Consumes:
- A store offering a current value and a subscription

Provides:
- The component re-renders only when the selected part changes

Invariants:
- The selector must return a primitive or a reference the value already holds; a new object each time never compares equal

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/store.ts`](../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/app/_components/useTabChat.ts`](../app/_components/useTabChat.ts.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](../components/ui/snap-view/SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](../components/ui/snap-view/SnapWindows.tsx.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../features/workbench/snapWorkbenchView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useStore`](#interface-useStore) | function | ×15 | ×20 | `select(value)` of `store`, re-rendering when it changes. `select` returns a primitive or a reference the value holds,… | `src/frontend/hooks/useStore.ts:7-10` |

<a id="interface-useStore"></a>

**`useStore`** · `src/frontend/hooks/useStore.ts:7-10` · function · ×15 files · ×20 uses

```ts
export function useStore<T, S = T>(store: Pick<Store<T>, "get" | "subscribe">, select: (value: T) => S = (value) => value as unknown as S): S
```

`select(value)` of `store`, re-rendering when it changes. `select` returns a primitive or a reference the value holds, never a new object.
