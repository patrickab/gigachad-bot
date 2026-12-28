# `src/frontend/components/ui/snap-view`

?

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`README.md`](snap-view/README.md.md)                 | ? |
| [`SidebarView.tsx`](snap-view/SidebarView.tsx.md)     | Shows the view docked in the left sidebar, under its bar, and lets it be dragged out again. |
| [`SnapBar.tsx`](snap-view/SnapBar.tsx.md)             | The bar above a floating or sidebar view: its name, the view's controls, dock buttons and close. |
| [`SnapContent.tsx`](snap-view/SnapContent.tsx.md)     | Renders each open view's content once and moves it between window, side panel and sidebar without remounting. |
| [`SnapWindows.tsx`](snap-view/SnapWindows.tsx.md)     | Draws the floating view windows and handles their dragging, resizing and snapping into docks. |
| [`TabView.tsx`](snap-view/TabView.tsx.md)             | A view filling a tab: the center of a workspace, for every kind without a surface of its own (`viewTabItem`). |
| [`content.ts`](snap-view/content.ts.md)               | Overviews at the left, content at the right: what is picked in an overview (a tool of the sidebar) opens in the side… |
| [`defineSnapView.ts`](snap-view/defineSnapView.ts.md) | The kinds of views that float and snap: a feature describes its view once with `defineSnapView` and opens it anywhere… |
| [`detachDrag.ts`](snap-view/detachDrag.ts.md)         | Drags a view out of its tab, side panel or sidebar so that it pops free as a floating window. |
| [`frame.ts`](snap-view/frame.ts.md)                   | The look of a view's frame: one rounded card, its bar divided from the content by a straight line. Resize ticks and… |
| [`magnet.ts`](snap-view/magnet.ts.md)                 | Where a dragged view lands and how it is drawn there: near an edge its frame stretches towards it, let go it springs… |
| [`openViews.ts`](snap-view/openViews.ts.md)           | Keeps which views are open beside the tabs, floating or docked, across reloads of the browser tab. |
| [`sidebarTools.ts`](snap-view/sidebarTools.ts.md)     | The tools of the left sidebar: views with a button in its head (`sidebarTool` of their `defineSnapView`), e.g. memory… |

## Imports from

- [`src/frontend/components/ui/`](../ui.md)
- [`src/frontend/contexts/`](../../contexts.md)
- [`src/frontend/hooks/`](../../hooks.md)
- [`src/frontend/lib/`](../../lib.md)
- [`src/frontend/lib/client/`](../../lib/client.md)
- [`src/frontend/lib/settings/`](../../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../../app/_components.md)
- [`src/frontend/features/editor/`](../../features/editor.md)
- [`src/frontend/features/editor/canvas/attachments/`](../../features/editor/canvas/attachments.md)
- [`src/frontend/features/factory/`](../../features/factory.md)
- [`src/frontend/features/memory/`](../../features/memory.md)
- [`src/frontend/features/navigation/`](../../features/navigation.md)
- [`src/frontend/features/pi/`](../../features/pi.md)
- [`src/frontend/features/pi/factory/`](../../features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](../../features/pi/findings.md)
- [`src/frontend/features/plugins/`](../../features/plugins.md)
- [`src/frontend/features/schedules/`](../../features/schedules.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../../features/zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`defineSnapView`](snap-view/defineSnapView.ts.md#interface-defineSnapView) | function | ×9 | ×19 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:37-40` |
| [`navigateView`](snap-view/openViews.ts.md#interface-navigateView) | function | ×7 | ×9 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:171-175` |
| [`showContent`](snap-view/content.ts.md#interface-showContent) | function | ×7 | ×11 | Show `path` of `kind` beside the tab in front, in place of what an overview opened there before. Returns the view's id. | `src/frontend/components/ui/snap-view/content.ts:16-18` |
| [`closeView`](snap-view/openViews.ts.md#interface-closeView) | function | ×5 | ×5 | Close the view's window or panel; what it shows stays. | `src/frontend/components/ui/snap-view/openViews.ts:183-187` |
| [`useIsContentShown`](snap-view/content.ts.md#interface-useIsContentShown) | function | ×5 | ×5 | Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel,… | `src/frontend/components/ui/snap-view/content.ts:49-58` |
| [`useIsToolShown`](snap-view/sidebarTools.ts.md#interface-useIsToolShown) | function | ×5 | ×5 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front, where it need not… | `src/frontend/components/ui/snap-view/sidebarTools.ts:33-38` |
| [`openSnapView`](snap-view/defineSnapView.ts.md#interface-openSnapView) | function | ×4 | ×4 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:60-62` |
| [`openViews`](snap-view/openViews.ts.md#interface-openViews) | constant | ×4 | ×6 |  | `src/frontend/components/ui/snap-view/openViews.ts:50` |
| [`useShownContent`](snap-view/content.ts.md#interface-useShownContent) | function | ×4 | ×4 | The `path` of `kind` last opened beside the tab in front or in a window, null without one. | `src/frontend/components/ui/snap-view/content.ts:21-24` |
| [`OpenView`](snap-view/openViews.ts.md#interface-OpenView) | interface | ×3 | ×5 |  | `src/frontend/components/ui/snap-view/openViews.ts:20-34` |
| [`SnapViewKind`](snap-view/defineSnapView.ts.md#interface-SnapViewKind) | interface | ×3 | ×3 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-26` |
| [`snapViewKind`](snap-view/defineSnapView.ts.md#interface-snapViewKind) | function | ×3 | ×4 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:50-52` |
| [`useDetachDrag`](snap-view/detachDrag.ts.md#interface-useDetachDrag) | function | ×3 | ×4 | The press handler of a handle that takes a view out of its place; `onDetach` opens its window at the given place once… | `src/frontend/components/ui/snap-view/detachDrag.ts:79-124` |
| [`SnapRect`](snap-view/openViews.ts.md#interface-SnapRect) | interface | ×2 | ×3 |  | `src/frontend/components/ui/snap-view/openViews.ts:10` |
| [`SnapSlot`](snap-view/SnapContent.tsx.md#interface-SnapSlot) | function | ×2 | ×2 | Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that… | `src/frontend/components/ui/snap-view/SnapContent.tsx:53-70` |
| [`floatViewsOfTab`](snap-view/openViews.ts.md#interface-floatViewsOfTab) | function | ×2 | ×2 | Show the views docked in tab `tabId` as windows, for one that goes without the user closing it; its own view goes with… | `src/frontend/components/ui/snap-view/openViews.ts:201-204` |
| [`frontTab`](snap-view/content.ts.md#interface-frontTab) | constant | ×2 | ×2 | Id of the tab in front, null before there is one. | `src/frontend/components/ui/snap-view/content.ts:13` |
| [`openSidebarTool`](snap-view/sidebarTools.ts.md#interface-openSidebarTool) | function | ×2 | ×2 | Show the tool at `path`: where it is open already, else in the sidebar, which it opens. | `src/frontend/components/ui/snap-view/sidebarTools.ts:79-87` |
| [`ownedViewId`](snap-view/openViews.ts.md#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:93-95` |
| [`returnView`](snap-view/openViews.ts.md#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:190-192` |
| [`BarButton`](snap-view/SnapBar.tsx.md#interface-BarButton) | function | ×1 | ×1 | A button of the bar, drawn like the delete button of an image on the canvas. | `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` |
| [`FRAME_RADIUS_PX`](snap-view/frame.ts.md#interface-FRAME_RADIUS_PX) | constant | ×1 | ×1 | Corner radius in px. | `src/frontend/components/ui/snap-view/frame.ts:5` |
| [`FRAME_RESIZE_TICKS`](snap-view/frame.ts.md#interface-FRAME_RESIZE_TICKS) | constant | ×1 | ×1 | Corner ticks, in a 16 px box at the bottom right. | `src/frontend/components/ui/snap-view/frame.ts:3` |
| [`InSnapBar`](snap-view/SnapContent.tsx.md#interface-InSnapBar) | function | ×1 | ×2 | Renders `children` into the bar of the frame view `id` lies in, nothing while it has none. | `src/frontend/components/ui/snap-view/SnapContent.tsx:146-149` |
| [`OpenItemProvider`](snap-view/SnapContent.tsx.md#interface-OpenItemProvider) | constant | ×1 | ×2 | Gives the views that fill a tab what `SnapContentLayer` gives the others. | `src/frontend/components/ui/snap-view/SnapContent.tsx:155` |
| [`OwnSnapContent`](snap-view/SnapContent.tsx.md#interface-OwnSnapContent) | function | ×1 | ×2 | Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it… | `src/frontend/components/ui/snap-view/SnapContent.tsx:103-125` |
| [`PUT_AWAY`](snap-view/openViews.ts.md#interface-PUT_AWAY) | constant | ×1 | ×1 | `dockedIn` of a tab's own view that shows nowhere: closing it would lose what the tab holds in it, e.g. unsaved text. | `src/frontend/components/ui/snap-view/openViews.ts:39` |
| [`SIDEBAR_DOCK`](snap-view/openViews.ts.md#interface-SIDEBAR_DOCK) | constant | ×1 | ×1 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:37` |
| [`SidebarHead`](snap-view/SidebarView.tsx.md#interface-SidebarHead) | function | ×1 | ×1 | The sidebar's top row. A docked tool is taken out by its button or by dragging the row. | `src/frontend/components/ui/snap-view/SidebarView.tsx:23-44` |
| [`SidebarTool`](snap-view/defineSnapView.ts.md#interface-SidebarTool) | interface | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:28-33` |
| [`SidebarView`](snap-view/SidebarView.tsx.md#interface-SidebarView) | function | ×1 | ×1 | `view` filling the left sidebar: a tool under the sidebar's own head, any other under its bar, where `onCollapse` shuts… | `src/frontend/components/ui/snap-view/SidebarView.tsx:47-61` |
| [`SnapContentLayer`](snap-view/SnapContent.tsx.md#interface-SnapContentLayer) | function | ×1 | ×1 | The content of every open view. Rendered once, inside the providers the views need. | `src/frontend/components/ui/snap-view/SnapContent.tsx:163-172` |
| [`SnapControls`](snap-view/SnapContent.tsx.md#interface-SnapControls) | function | ×1 | ×1 | Where a frame's bar shows the controls of view `id`. | `src/frontend/components/ui/snap-view/SnapContent.tsx:131-143` |
| [`SnapParams`](snap-view/openViews.ts.md#interface-SnapParams) | interface | ×1 | ×2 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:13-18` |
| [`SnapWindows`](snap-view/SnapWindows.tsx.md#interface-SnapWindows) | function | ×1 | ×1 | Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the… | `src/frontend/components/ui/snap-view/SnapWindows.tsx:207-249` |
| [`TabView`](snap-view/TabView.tsx.md#interface-TabView) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/TabView.tsx:34-39` |
| [`closeViewsOfTab`](snap-view/openViews.ts.md#interface-closeViewsOfTab) | function | ×1 | ×1 | Close the views docked in tab `tabId` and its own one, for a tab the user closes. | `src/frontend/components/ui/snap-view/openViews.ts:207-210` |
| [`dockInSidebar`](snap-view/sidebarTools.ts.md#interface-dockInSidebar) | function | ×1 | ×1 | Show the open view in the left sidebar, in place of what it shows. | `src/frontend/components/ui/snap-view/sidebarTools.ts:60-66` |
| [`dockView`](snap-view/openViews.ts.md#interface-dockView) | function | ×1 | ×1 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:120-126` |
| [`findView`](snap-view/openViews.ts.md#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:70-72` |
| [`floatOwnView`](snap-view/openViews.ts.md#interface-floatOwnView) | function | ×1 | ×1 | Take the view tab `owner` renders itself out of it into a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:98-104` |
| [`floatView`](snap-view/openViews.ts.md#interface-floatView) | function | ×1 | ×2 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:114-117` |
| [`isSidebarTool`](snap-view/sidebarTools.ts.md#interface-isSidebarTool) | function | ×1 | ×1 | Whether the open view is one of the sidebar's tools. | `src/frontend/components/ui/snap-view/sidebarTools.ts:23-25` |
| [`relocateViewProject`](snap-view/openViews.ts.md#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:213-219` |
| [`returnClosedView`](snap-view/openViews.ts.md#interface-returnClosedView) | function | ×1 | ×2 | Give the view tab `owner` renders itself back to it when its window was closed; one still in a window or panel stays… | `src/frontend/components/ui/snap-view/openViews.ts:195-198` |
| [`toggleToolByKey`](snap-view/sidebarTools.ts.md#interface-toggleToolByKey) | function | ×1 | ×1 | What a tool's shortcut does: shows the tool, also in a shut or covered sidebar, or closes it when it is on screen. | `src/frontend/components/ui/snap-view/sidebarTools.ts:90-103` |
| [`useFrontContent`](snap-view/content.ts.md#interface-useFrontContent) | function | ×1 | ×1 | Of several `kinds` one overview opens: the view on screen that came to the front last, null without one. | `src/frontend/components/ui/snap-view/content.ts:30-37` |
| [`useIsInSidebar`](snap-view/sidebarTools.ts.md#interface-useIsInSidebar) | function | ×1 | ×1 | Whether the view `id` lies in the left sidebar, where it is slim. | `src/frontend/components/ui/snap-view/sidebarTools.ts:28-30` |
| [`useOpenItem`](snap-view/SnapContent.tsx.md#interface-useOpenItem) | function | ×1 | ×1 | Shows an item in the tabs, for a view's content, which lies outside of them. | `src/frontend/components/ui/snap-view/SnapContent.tsx:158-160` |
| [`useReportCovered`](snap-view/content.ts.md#interface-useReportCovered) | function | ×1 | ×1 | The side panel tells whether it covers the view `id` docked in it. | `src/frontend/components/ui/snap-view/content.ts:40-46` |
| [`useSidebarView`](snap-view/SidebarView.tsx.md#interface-useSidebarView) | function | ×1 | ×1 | The view docked in the left sidebar, null without one. | `src/frontend/components/ui/snap-view/SidebarView.tsx:18-20` |
| [`viewTabItem`](snap-view/defineSnapView.ts.md#interface-viewTabItem) | function | ×1 | ×1 | What a tab shows for the view, null for one only its own tab renders. | `src/frontend/components/ui/snap-view/defineSnapView.ts:43-47` |
| [`watchOpenViews`](snap-view/openViews.ts.md#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:237-255` |

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:37-40` · function · ×9 files · ×19 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:171-175` · function · ×7 files · ×9 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

**`showContent`** · `src/frontend/components/ui/snap-view/content.ts:16-18` · function · ×7 files · ×11 uses

```ts
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string
```

Show `path` of `kind` beside the tab in front, in place of what an overview opened there before. Returns the view's id.

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:183-187` · function · ×5 files · ×5 uses

```ts
export function closeView(id: string)
```

Close the view's window or panel; what it shows stays.

**`useIsContentShown`** · `src/frontend/components/ui/snap-view/content.ts:49-58` · function · ×5 files · ×5 uses

```ts
export function useIsContentShown(id: string): boolean
```

Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel, where it need not refresh.

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:33-38` · function · ×5 files · ×5 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front, where it need not refresh.

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:60-62` · function · ×4 files · ×4 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:50` · constant · ×4 files · ×6 uses

```ts
export const openViews
```

**`useShownContent`** · `src/frontend/components/ui/snap-view/content.ts:21-24` · function · ×4 files · ×4 uses

```ts
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null
```

The `path` of `kind` last opened beside the tab in front or in a window, null without one.

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:20-34` · interface · ×3 files · ×5 uses

```ts
export interface OpenView extends SnapParams
```

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-26` · interface · ×3 files · ×3 uses

```ts
export interface SnapViewKind
```

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:50-52` · function · ×3 files · ×4 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

**`useDetachDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:79-124` · function · ×3 files · ×4 uses

```ts
export function useDetachDrag({ subject, id }: { subject: string; id?: string }, onDetach: (rect: SnapRect) => string | null | Promise<string | null>): (event: ReactPointerEvent<HTMLElement>) => void
```

The press handler of a handle that takes a view out of its place; `onDetach` opens its window at the given place once it popped free, and answers the view's id or null.

- `id` is the open view's, undefined for one that shows only in a tab of its own
- Unmounting or another `subject` (what the handle takes out was deleted or renamed elsewhere) before that ends the drag without detaching

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:10` · interface · ×2 files · ×3 uses

```ts
export interface SnapRect
```

**`SnapSlot`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:53-70` · function · ×2 files · ×2 uses

```tsx
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string })
```

Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over.

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:201-204` · function · ×2 files · ×2 uses

```ts
export function floatViewsOfTab(tabId: string)
```

Show the views docked in tab `tabId` as windows, for one that goes without the user closing it; its own view goes with it.

**`frontTab`** · `src/frontend/components/ui/snap-view/content.ts:13` · constant · ×2 files · ×2 uses

```ts
export const frontTab
```

Id of the tab in front, null before there is one.

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:79-87` · function · ×2 files · ×2 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string)
```

Show the tool at `path`: where it is open already, else in the sidebar, which it opens.

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:93-95` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` tab `owner` renders itself, open or not.

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:190-192` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

**`BarButton`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` · function · ×1 files · ×1 uses

```tsx
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean })
```

A button of the bar, drawn like the delete button of an image on the canvas.

**`FRAME_RADIUS_PX`** · `src/frontend/components/ui/snap-view/frame.ts:5` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RADIUS_PX
```

Corner radius in px.

**`FRAME_RESIZE_TICKS`** · `src/frontend/components/ui/snap-view/frame.ts:3` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RESIZE_TICKS
```

Corner ticks, in a 16 px box at the bottom right.

**`InSnapBar`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:146-149` · function · ×1 files · ×2 uses

```tsx
export function InSnapBar({ id, children }: { id: string; children: ReactNode })
```

Renders `children` into the bar of the frame view `id` lies in, nothing while it has none.

**`OpenItemProvider`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:155` · constant · ×1 files · ×2 uses

```tsx
export const OpenItemProvider
```

Gives the views that fill a tab what `SnapContentLayer` gives the others.

**`OwnSnapContent`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:103-125` · function · ×1 files · ×2 uses

```tsx
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode })
```

Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.

- The tab renders a `SnapSlot` for it too, which shows it while no frame does
- `isInFrame` tells whether one does: only then it is a box with its own keys

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:39` · constant · ×1 files · ×1 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a tab's own view that shows nowhere: closing it would lose what the tab holds in it, e.g. unsaved text.

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:37` · constant · ×1 files · ×1 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

**`SidebarHead`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:23-44` · function · ×1 files · ×1 uses

```tsx
export function SidebarHead({ hasTools, onCollapse }: { hasTools: boolean; onCollapse: () => void })
```

The sidebar's top row. A docked tool is taken out by its button or by dragging the row.

**`SidebarTool`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:28-33` · interface · ×1 files · ×1 uses

```ts
export interface SidebarTool
```

**`SidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:47-61` · function · ×1 files · ×1 uses

```tsx
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void })
```

`view` filling the left sidebar: a tool under the sidebar's own head, any other under its bar, where `onCollapse` shuts the sidebar.

**`SnapContentLayer`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:163-172` · function · ×1 files · ×1 uses

```tsx
export function SnapContentLayer({ onOpenItem = openNothing }: { onOpenItem?: (item: WorkspaceItem) => void })
```

The content of every open view. Rendered once, inside the providers the views need.

**`SnapControls`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:131-143` · function · ×1 files · ×1 uses

```tsx
export function SnapControls({ id }: { id: string })
```

Where a frame's bar shows the controls of view `id`.

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:13-18` · interface · ×1 files · ×2 uses

```ts
export interface SnapParams
```

What a view shows; one kind shows the same `path` of the same project only once.

**`SnapWindows`** · `src/frontend/components/ui/snap-view/SnapWindows.tsx:207-249` · function · ×1 files · ×1 uses

```tsx
export function SnapWindows({ activeTabId, onOpenAsTab, onDockInSidebar, onDocked }: { activeTabId: string | null; onOpenAsTab: (view: OpenView) => void; onDockInSidebar: (view: OpenView) => void; onDocked?: (view: OpenView) => void })
```

Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the sidebar, `onDocked` hears of both.

**`TabView`** · `src/frontend/components/ui/snap-view/TabView.tsx:34-39` · function · ×1 files · ×1 uses

```tsx
export function TabView({ item }: { item: WorkspaceItem })
```

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:207-210` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

Close the views docked in tab `tabId` and its own one, for a tab the user closes.

**`dockInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:60-66` · function · ×1 files · ×1 uses

```ts
export function dockInSidebar(id: string)
```

Show the open view in the left sidebar, in place of what it shows.

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:120-126` · function · ×1 files · ×1 uses

```ts
export function dockView(id: string, dock: string)
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again.

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:98-104` · function · ×1 files · ×1 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Take the view tab `owner` renders itself out of it into a window on top. Returns its id.

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:114-117` · function · ×1 files · ×2 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

Whether the open view is one of the sidebar's tools.

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:213-219` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:195-198` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give the view tab `owner` renders itself back to it when its window was closed; one still in a window or panel stays there.

**`toggleToolByKey`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:90-103` · function · ×1 files · ×1 uses

```ts
export function toggleToolByKey(tool: SnapViewKind)
```

What a tool's shortcut does: shows the tool, also in a shut or covered sidebar, or closes it when it is on screen.

**`useFrontContent`** · `src/frontend/components/ui/snap-view/content.ts:30-37` · function · ×1 files · ×1 uses

```ts
export function useFrontContent(kinds: readonly string[]): OpenView | null
```

Of several `kinds` one overview opens: the view on screen that came to the front last, null without one.

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function useIsInSidebar(id: string): boolean
```

Whether the view `id` lies in the left sidebar, where it is slim.

**`useOpenItem`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:158-160` · function · ×1 files · ×1 uses

```tsx
export function useOpenItem(): (item: WorkspaceItem) => void
```

Shows an item in the tabs, for a view's content, which lies outside of them.

**`useReportCovered`** · `src/frontend/components/ui/snap-view/content.ts:40-46` · function · ×1 files · ×1 uses

```ts
export function useReportCovered(id: string, isCovered: boolean)
```

The side panel tells whether it covers the view `id` docked in it.

**`useSidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:18-20` · function · ×1 files · ×1 uses

```tsx
export function useSidebarView(): OpenView | null
```

The view docked in the left sidebar, null without one.

**`viewTabItem`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:43-47` · function · ×1 files · ×1 uses

```ts
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null
```

What a tab shows for the view, null for one only its own tab renders.

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:237-255` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name
