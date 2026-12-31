# `src/frontend/lib/store.ts`

Minimal shared store: one value outside React that tells its subscribers when it is replaced

Provides:
- Subscribers are called before a write returns

Facts:
- Setting an equal value still notifies every subscriber
- The value must be replaced, not mutated, for React readers to notice a change
- A listener that throws keeps the ones after it from being called

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/ui/SidebarTakeover.tsx`](../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/center.ts`](../components/ui/center.ts.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](../components/ui/snap-view/detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](../features/chat/chatStore.ts.md)
- [`src/frontend/features/editor/ReplacedTexts.tsx`](../features/editor/ReplacedTexts.tsx.md)
- [`src/frontend/features/editor/canvas/camera/liveCamera.ts`](../features/editor/canvas/camera/liveCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/factory/panel/useBrainstorm.ts`](../features/factory/panel/useBrainstorm.ts.md)
- [`src/frontend/features/factory/useFactoryTasks.ts`](../features/factory/useFactoryTasks.ts.md)
- [`src/frontend/features/memory/useMemoryLibrary.ts`](../features/memory/useMemoryLibrary.ts.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/pi/frontThread.ts`](../features/pi/frontThread.ts.md)
- [`src/frontend/features/pi/repo-map/repoGraphs.ts`](../features/pi/repo-map/repoGraphs.ts.md)
- [`src/frontend/features/pi/session-page/shownOverviews.ts`](../features/pi/session-page/shownOverviews.ts.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/store/libraryItems.ts`](../features/store/libraryItems.ts.md)
- [`src/frontend/features/threads/useThreadFollowUps.ts`](../features/threads/useThreadFollowUps.ts.md)
- [`src/frontend/features/workbench/arrangement.ts`](../features/workbench/arrangement.ts.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](../features/zettelkasten/useZettelkasten.ts.md)
- [`src/frontend/hooks/useStore.ts`](../hooks/useStore.ts.md)
- [`src/frontend/lib/ambientCanvas.ts`](ambientCanvas.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](client/state/liveThread.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](workbenchLead.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createStore`](#interface-createStore) | function | ×28 | ×40 |  | `src/frontend/lib/store.ts:10-24` |
| [`Store`](#interface-Store) | interface | ×6 | ×6 | `set` replaces the value and calls every subscriber before it returns. | `src/frontend/lib/store.ts:4-8` |

<a id="interface-createStore"></a>

**`createStore`** · `src/frontend/lib/store.ts:10-24` · function · ×28 files · ×40 uses

```ts
export function createStore<T>(initial: T): Store<T>
```

<a id="interface-Store"></a>

**`Store`** · `src/frontend/lib/store.ts:4-8` · interface · ×6 files · ×6 uses

```ts
export interface Store<T>
```

`set` replaces the value and calls every subscriber before it returns.
