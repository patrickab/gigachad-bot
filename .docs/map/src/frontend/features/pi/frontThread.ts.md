# `src/frontend/features/pi/frontThread.ts`

Publishes the agent thread in front, so the left sidebar's overviews can follow it and act on it.

Consumes:
- The tab contexts and the tab's file panel

Provides:
- A store with the thread's id (null before it started), the folder it is shown under (the main checkout for one in a worktree), whether it started factory work, insert into its composer and opening of a file beside it
- A component a thread's tab renders to publish itself while active

Invariants:
- `insert` is stable: its identity tells which publisher may clear the store
- The publisher is rendered inside the tab's file panel

State:
- The front thread in a module-wide store

Facts:
- Switching to another kind of tab keeps the last thread; it is cleared when its tab is gone or shows another thread
- Opening a file first brings the thread's tab to the front

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../editor/FilePanel.tsx.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/factory/FactoryAnalyticsPage.tsx`](factory/FactoryAnalyticsPage.tsx.md)
- [`src/frontend/features/pi/factory/ThreadItemPage.tsx`](factory/ThreadItemPage.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](projectThread.ts.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](repo-map/snapRepoMapView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`frontThread`](#interface-frontThread) | constant | ×8 | ×12 |  | `src/frontend/features/pi/frontThread.ts:26` |
| [`FrontThread`](#interface-FrontThread) | interface | ×2 | ×4 |  | `src/frontend/features/pi/frontThread.ts:11-24` |
| [`PublishFrontThread`](#interface-PublishFrontThread) | function | ×1 | ×2 | Publishes its thread while the tab around it is active. Render inside the tab's file panel; `insert` must be stable. | `src/frontend/features/pi/frontThread.ts:29-46` |

<a id="interface-frontThread"></a>

**`frontThread`** · `src/frontend/features/pi/frontThread.ts:26` · constant · ×8 files · ×12 uses

```ts
export const frontThread
```

<a id="interface-FrontThread"></a>

**`FrontThread`** · `src/frontend/features/pi/frontThread.ts:11-24` · interface · ×2 files · ×4 uses

```ts
export interface FrontThread
```

<a id="interface-PublishFrontThread"></a>

**`PublishFrontThread`** · `src/frontend/features/pi/frontThread.ts:29-46` · function · ×1 files · ×2 uses

```ts
export function PublishFrontThread({ threadId, repo, isFactorySession, insert }: Omit<FrontThread, "openFile" | "tabId">): null
```

Publishes its thread while the tab around it is active. Render inside the tab's file panel; `insert` must be stable.
