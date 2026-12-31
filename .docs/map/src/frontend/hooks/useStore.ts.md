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
- [`src/frontend/components/ui/AmbientCopy.tsx`](../components/ui/AmbientCopy.tsx.md)
- [`src/frontend/components/ui/CoverCenterButton.tsx`](../components/ui/CoverCenterButton.tsx.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](../components/ui/snap-view/SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](../components/ui/snap-view/SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](../components/ui/snap-view/Stage.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/chat/ContextUsage.tsx`](../features/chat/ContextUsage.tsx.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/ReplacedTexts.tsx`](../features/editor/ReplacedTexts.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../features/editor/canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`](../features/editor/canvas/camera/CanvasDotGrid.tsx.md)
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](../features/editor/canvas/camera/CanvasMinimap.tsx.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](../features/pi/factory/FactoryCompanion.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](../features/pi/factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](../features/pi/projectThread.ts.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/repoGraphs.ts`](../features/pi/repo-map/repoGraphs.ts.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/pi/session-page/OpenCount.tsx`](../features/pi/session-page/OpenCount.tsx.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](../features/pi/session-page/useOverviewOnEntry.ts.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/store/libraryItems.ts`](../features/store/libraryItems.ts.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](../features/workbench/WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/arrangement.ts`](../features/workbench/arrangement.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](../features/zettelkasten/useZettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useStore`](#interface-useStore) | function | ×43 | ×73 | `select` must return a primitive or a reference the value holds, never a new object. | `src/frontend/hooks/useStore.ts:8-11` |

<a id="interface-useStore"></a>

**`useStore`** · `src/frontend/hooks/useStore.ts:8-11` · function · ×43 files · ×73 uses

```ts
export function useStore<T, S = T>(store: Pick<Store<T>, "get" | "subscribe">, select: (value: T) => S = (value) => value as unknown as S): S
```

`select` must return a primitive or a reference the value holds, never a new object.
