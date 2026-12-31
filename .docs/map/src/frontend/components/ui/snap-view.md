# `src/frontend/components/ui/snap-view`

Lets views float as windows or dock in the sidebar, side panel or a tab, keeping their content as they move.

Features of the desktop workspace, such as memory or plugins, use it so that the user can move their content around without losing what is in it. A feature describes its view once with `defineSnapView` and opens it from there; a new view that floats or docks is to be built on this, and the directory's README kept current with it (AGENTS.md).

Opening a view records it in one store of open views, saved in sessionStorage so that it returns after a reload of the browser tab; without session storage it lasts only until the reload. A single content layer renders each open view's content and moves it between window, side panel and sidebar without remounting it, while content that a tab renders itself stays inside that tab's contexts. Dragging a view's handle pops it out as a window, and dropping a window on an edge docks it.

## Boundaries

- Imports no feature directory: features define their views here and depend on it

## Where to change

- Change where a dragged window lands and how edges pull at it: `src/frontend/components/ui/snap-view/SnapWindows.tsx`, `src/frontend/components/ui/snap-view/magnet.ts`
- Change the tools with a button in the left sidebar's head, such as memory: `src/frontend/components/ui/snap-view/SidebarView.tsx`, `src/frontend/components/ui/snap-view/sidebarTools.ts`
- Change what survives a reload or follows renamed and deleted files: `src/frontend/components/ui/snap-view/openViews.ts`
- Change what picking an item in an overview opens beside the front tab: `src/frontend/components/ui/snap-view/content.ts`

## Parent

- [`src/frontend/components/ui/`](../ui.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`ModeKeys.tsx`](snap-view/ModeKeys.tsx.md)           | Handles the modes' keyboard: Alt and a letter toggles one, arrows walk its list, Escape steps out. |
| [`README.md`](snap-view/README.md.md)                 | Guide to views that float, dock or fill a tab: how to add one, make it a sidebar mode and open its entries. |
| [`SidebarView.tsx`](snap-view/SidebarView.tsx.md)     | The left sidebar's head with tool buttons, and the view docked in the sidebar in place of the navigation. |
| [`SnapBar.tsx`](snap-view/SnapBar.tsx.md)             | Title bar of a floating view or one docked in the left sidebar, used to drag and close it. |
| [`SnapContent.tsx`](snap-view/SnapContent.tsx.md)     | Renders each open view's content once and moves it between window, side panel and sidebar without remounting. |
| [`SnapWindows.tsx`](snap-view/SnapWindows.tsx.md)     | Draws the floating view windows and handles their dragging, resizing and snapping into docks. |
| [`Stage.tsx`](snap-view/Stage.tsx.md)                 | The middle of a tab: a view opened on its stage slides over the chat, which stays mounted beneath and cannot be reached… |
| [`TabView.tsx`](snap-view/TabView.tsx.md)             | Shows a floating view as the content of a tab. |
| [`content.ts`](snap-view/content.ts.md)               | Opens an entry picked in an overview beside the front tab and tells which views are on screen. |
| [`defineSnapView.ts`](snap-view/defineSnapView.ts.md) | Registry of view kinds that float, dock or fill a tab, through which a feature defines and opens its view. |
| [`detachDrag.ts`](snap-view/detachDrag.ts.md)         | Drags a view out of its tab, side panel or sidebar so that it pops free as a floating window. |
| [`frame.ts`](snap-view/frame.ts.md)                   | Shared sizes and styles of a floating view's frame. |
| [`magnet.ts`](snap-view/magnet.ts.md)                 | Works out where a dragged view would land (tab, side panel or sidebar) and how strongly edges pull. |
| [`openViews.ts`](snap-view/openViews.ts.md)           | Keeps which views are open beside the tabs, floating or docked, across reloads of the browser tab. |
| [`sidebarTools.ts`](snap-view/sidebarTools.ts.md)     | Runs the modes: left sidebar tools such as the factory, entered and left per tab with everything opened from them. |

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
- [`src/frontend/features/pi/repo-map/`](../../features/pi/repo-map.md)
- [`src/frontend/features/pi/session-page/`](../../features/pi/session-page.md)
- [`src/frontend/features/plugins/`](../../features/plugins.md)
- [`src/frontend/features/schedules/`](../../features/schedules.md)
- [`src/frontend/features/workbench/`](../../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../../features/zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`showContent`](snap-view/content.ts.md#interface-showContent) | function | ×12 | ×14 | Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without… | `src/frontend/components/ui/snap-view/content.ts:17-19` |
| [`defineSnapView`](snap-view/defineSnapView.ts.md#interface-defineSnapView) | function | ×11 | ×24 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:48-51` |
| [`navigateView`](snap-view/openViews.ts.md#interface-navigateView) | function | ×8 | ×10 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:249-253` |
| [`openViews`](snap-view/openViews.ts.md#interface-openViews) | constant | ×7 | ×13 | In stacking order, the last one on top. | `src/frontend/components/ui/snap-view/openViews.ts:54` |
| [`useIsContentShown`](snap-view/content.ts.md#interface-useIsContentShown) | function | ×7 | ×9 | Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel. | `src/frontend/components/ui/snap-view/content.ts:63-72` |
| [`closeView`](snap-view/openViews.ts.md#interface-closeView) | function | ×6 | ×7 | Close the view wherever it shows; one that its tab renders is only put away. | `src/frontend/components/ui/snap-view/openViews.ts:261-265` |
| [`useIsToolShown`](snap-view/sidebarTools.ts.md#interface-useIsToolShown) | function | ×6 | ×6 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:100-105` |
| [`OpenView`](snap-view/openViews.ts.md#interface-OpenView) | interface | ×5 | ×7 |  | `src/frontend/components/ui/snap-view/openViews.ts:19-37` |
| [`frontTab`](snap-view/content.ts.md#interface-frontTab) | constant | ×5 | ×7 | Id of the tab in front, null before there is one; set by the app. | `src/frontend/components/ui/snap-view/content.ts:11` |
| [`useShownContent`](snap-view/content.ts.md#interface-useShownContent) | function | ×5 | ×5 | The `path` of `kind` last opened beside the tab in front or in a window, null without one. | `src/frontend/components/ui/snap-view/content.ts:29-32` |
| [`openSnapView`](snap-view/defineSnapView.ts.md#interface-openSnapView) | function | ×4 | ×4 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:71-73` |
| [`snapViewKind`](snap-view/defineSnapView.ts.md#interface-snapViewKind) | function | ×4 | ×5 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:61-63` |
| [`useDetachDrag`](snap-view/detachDrag.ts.md#interface-useDetachDrag) | function | ×4 | ×5 | The press handler of a handle that takes a view out of its place. Once it popped free, `onDetach` opens its window at… | `src/frontend/components/ui/snap-view/detachDrag.ts:76-121` |
| [`SnapRect`](snap-view/openViews.ts.md#interface-SnapRect) | interface | ×3 | ×4 |  | `src/frontend/components/ui/snap-view/openViews.ts:7` |
| [`SnapSlot`](snap-view/SnapContent.tsx.md#interface-SnapSlot) | function | ×3 | ×9 | Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that… | `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` |
| [`openSidebarTool`](snap-view/sidebarTools.ts.md#interface-openSidebarTool) | function | ×3 | ×3 | Show the tool at `path`: in its window when it has one, else as the mode of the tab in front, for the project… | `src/frontend/components/ui/snap-view/sidebarTools.ts:251-256` |
| [`returnToDefaultView`](snap-view/sidebarTools.ts.md#interface-returnToDefaultView) | function | ×3 | ×3 | After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the… | `src/frontend/components/ui/snap-view/sidebarTools.ts:227-230` |
| [`toggleMode`](snap-view/sidebarTools.ts.md#interface-toggleMode) | function | ×3 | ×3 | Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. A tool in a window closes,… | `src/frontend/components/ui/snap-view/sidebarTools.ts:233-243` |
| [`useOpenItem`](snap-view/SnapContent.tsx.md#interface-useOpenItem) | function | ×3 | ×3 | Shows an item in the tabs, for the content of a view. | `src/frontend/components/ui/snap-view/SnapContent.tsx:153-155` |
| [`OwnSnapContent`](snap-view/SnapContent.tsx.md#interface-OwnSnapContent) | function | ×2 | ×6 | Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it… | `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` |
| [`PUT_AWAY`](snap-view/openViews.ts.md#interface-PUT_AWAY) | constant | ×2 | ×2 | `dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool… | `src/frontend/components/ui/snap-view/openViews.ts:42` |
| [`SIDEBAR_DOCK`](snap-view/openViews.ts.md#interface-SIDEBAR_DOCK) | constant | ×2 | ×3 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:40` |
| [`SnapViewKind`](snap-view/defineSnapView.ts.md#interface-SnapViewKind) | interface | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-28` |
| [`enterMode`](snap-view/sidebarTools.ts.md#interface-enterMode) | function | ×2 | ×2 | Open the tool in the sidebar as the mode of the tab in front, in place of the mode before. | `src/frontend/components/ui/snap-view/sidebarTools.ts:151-166` |
| [`floatOwnView`](snap-view/openViews.ts.md#interface-floatOwnView) | function | ×2 | ×2 | Show the view that tab `owner` renders itself as a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:149-155` |
| [`floatViewsOfTab`](snap-view/openViews.ts.md#interface-floatViewsOfTab) | function | ×2 | ×2 | For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it. | `src/frontend/components/ui/snap-view/openViews.ts:279-282` |
| [`isSidebarTool`](snap-view/sidebarTools.ts.md#interface-isSidebarTool) | function | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:91-93` |
| [`leaveMode`](snap-view/sidebarTools.ts.md#interface-leaveMode) | function | ×2 | ×5 | Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:191-200` |
| [`ownedViewId`](snap-view/openViews.ts.md#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` that tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:144-146` |
| [`returnView`](snap-view/openViews.ts.md#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:268-270` |
| [`uncoverTab`](snap-view/sidebarTools.ts.md#interface-uncoverTab) | constant | ×2 | ×3 | Close what covers the whole tab in front. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:219` |
| [`useSidebarView`](snap-view/SidebarView.tsx.md#interface-useSidebarView) | function | ×2 | ×2 | The view docked in the left sidebar, null without one. | `src/frontend/components/ui/snap-view/SidebarView.tsx:20-22` |
| [`BarButton`](snap-view/SnapBar.tsx.md#interface-BarButton) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` |
| [`FRAME_RADIUS_PX`](snap-view/frame.ts.md#interface-FRAME_RADIUS_PX) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/frame.ts:4` |
| [`FRAME_RESIZE_TICKS`](snap-view/frame.ts.md#interface-FRAME_RESIZE_TICKS) | constant | ×1 | ×1 | SVG path of the resize ticks, in a 16 px box at the bottom right. | `src/frontend/components/ui/snap-view/frame.ts:3` |
| [`InSnapBar`](snap-view/SnapContent.tsx.md#interface-InSnapBar) | function | ×1 | ×2 | Renders `children` into the bar of the frame view `id` lies in, nothing while it has none. | `src/frontend/components/ui/snap-view/SnapContent.tsx:141-144` |
| [`ModeKeys`](snap-view/ModeKeys.tsx.md#interface-ModeKeys) | function | ×1 | ×1 | `repoInFront` names the checkout of the project in front when no session tells it. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:37-73` |
| [`OpenItemProvider`](snap-view/SnapContent.tsx.md#interface-OpenItemProvider) | constant | ×1 | ×2 | Lets `useOpenItem` work in views that fill a tab. | `src/frontend/components/ui/snap-view/SnapContent.tsx:150` |
| [`SidebarHead`](snap-view/SidebarView.tsx.md#interface-SidebarHead) | function | ×1 | ×1 | The sidebar's top row. Dragging it takes a docked tool out. | `src/frontend/components/ui/snap-view/SidebarView.tsx:25-47` |
| [`SidebarView`](snap-view/SidebarView.tsx.md#interface-SidebarView) | function | ×1 | ×1 | `view` filling the left sidebar, one that is no tool under a bar of its own with a button for `onCollapse`. | `src/frontend/components/ui/snap-view/SidebarView.tsx:50-65` |
| [`SnapContentLayer`](snap-view/SnapContent.tsx.md#interface-SnapContentLayer) | function | ×1 | ×1 | The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the… | `src/frontend/components/ui/snap-view/SnapContent.tsx:158-169` |
| [`SnapControls`](snap-view/SnapContent.tsx.md#interface-SnapControls) | function | ×1 | ×1 | Where a frame's bar shows the controls of view `id`. | `src/frontend/components/ui/snap-view/SnapContent.tsx:126-138` |
| [`SnapParams`](snap-view/openViews.ts.md#interface-SnapParams) | interface | ×1 | ×2 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:10-17` |
| [`SnapWindows`](snap-view/SnapWindows.tsx.md#interface-SnapWindows) | function | ×1 | ×1 | Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDocked` hears of a view docked… | `src/frontend/components/ui/snap-view/SnapWindows.tsx:201-242` |
| [`Stage`](snap-view/Stage.tsx.md#interface-Stage) | function | ×1 | ×2 | `children` with the enclosing tab's stage over them. The box around needs a position. | `src/frontend/components/ui/snap-view/Stage.tsx:32-48` |
| [`TabView`](snap-view/TabView.tsx.md#interface-TabView) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/TabView.tsx:33-38` |
| [`closePagesOverCompanion`](snap-view/sidebarTools.ts.md#interface-closePagesOverCompanion) | function | ×1 | ×1 | Close what was opened from the mode over its companion. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:178-188` |
| [`closeViewsOfTab`](snap-view/openViews.ts.md#interface-closeViewsOfTab) | function | ×1 | ×1 | For a tab the user closes: closes the views docked in it and its own one. | `src/frontend/components/ui/snap-view/openViews.ts:285-288` |
| [`dockInSidebar`](snap-view/sidebarTools.ts.md#interface-dockInSidebar) | function | ×1 | ×1 | Show the open view in the left sidebar. A tool there closes; any other view is covered by a tool and floats again for… | `src/frontend/components/ui/snap-view/sidebarTools.ts:130-135` |
| [`dockView`](snap-view/openViews.ts.md#interface-dockView) | function | ×1 | ×1 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:171-177` |
| [`findView`](snap-view/openViews.ts.md#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:114-116` |
| [`floatView`](snap-view/openViews.ts.md#interface-floatView) | function | ×1 | ×2 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:165-168` |
| [`isContentInSight`](snap-view/content.ts.md#interface-isContentInSight) | function | ×1 | ×1 | Whether a view of `kind` can be seen beside the tab in front. | `src/frontend/components/ui/snap-view/content.ts:57-60` |
| [`isCoveredInSidebar`](snap-view/openViews.ts.md#interface-isCoveredInSidebar) | function | ×1 | ×2 | Whether a tool took the view's place in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:57-59` |
| [`isInWindow`](snap-view/ModeKeys.tsx.md#interface-isInWindow) | function | ×1 | ×1 | Whether `target` lies in a floating window, whose Escape is its own. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:17-21` |
| [`isModeOpen`](snap-view/sidebarTools.ts.md#interface-isModeOpen) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:175` |
| [`lastModeRepo`](snap-view/sidebarTools.ts.md#interface-lastModeRepo) | constant | ×1 | ×1 | The checkout a mode was last opened for, null before the first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:79` |
| [`modeRepo`](snap-view/sidebarTools.ts.md#interface-modeRepo) | constant | ×1 | ×2 | `useModeRepo` outside of rendering. | `src/frontend/components/ui/snap-view/sidebarTools.ts:76` |
| [`openView`](snap-view/openViews.ts.md#interface-openView) | function | ×1 | ×1 | Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the… | `src/frontend/components/ui/snap-view/openViews.ts:131-141` |
| [`relocateViewProject`](snap-view/openViews.ts.md#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:291-297` |
| [`returnClosedView`](snap-view/openViews.ts.md#interface-returnClosedView) | function | ×1 | ×2 | Give tab `owner` its own view back when that was closed; one still in a window or panel stays there. | `src/frontend/components/ui/snap-view/openViews.ts:273-276` |
| [`showOwnBeside`](snap-view/openViews.ts.md#interface-showOwnBeside) | function | ×1 | ×1 | Show the view of `kind` that tab `tabId` has for itself in front in its side panel; other tabs keep theirs. An open… | `src/frontend/components/ui/snap-view/openViews.ts:199-206` |
| [`showStage`](snap-view/content.ts.md#interface-showStage) | function | ×1 | ×3 | Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab. | `src/frontend/components/ui/snap-view/content.ts:22-26` |
| [`sidebarToolKinds`](snap-view/defineSnapView.ts.md#interface-sidebarToolKinds) | function | ×1 | ×1 | The kinds with a `sidebarTool`, in the order of their buttons. | `src/frontend/components/ui/snap-view/defineSnapView.ts:66-68` |
| [`stepOutOfMode`](snap-view/sidebarTools.ts.md#interface-stepOutOfMode) | function | ×1 | ×1 | Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then… | `src/frontend/components/ui/snap-view/sidebarTools.ts:222-224` |
| [`stepOutOfTab`](snap-view/content.ts.md#interface-stepOutOfTab) | constant | ×1 | ×2 | One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open. | `src/frontend/components/ui/snap-view/content.ts:14` |
| [`useFrontContent`](snap-view/content.ts.md#interface-useFrontContent) | function | ×1 | ×1 | The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any. | `src/frontend/components/ui/snap-view/content.ts:38-45` |
| [`useIsInSidebar`](snap-view/sidebarTools.ts.md#interface-useIsInSidebar) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:95-97` |
| [`useModeRepo`](snap-view/sidebarTools.ts.md#interface-useModeRepo) | function | ×1 | ×1 | The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:82-84` |
| [`useReportCovered`](snap-view/content.ts.md#interface-useReportCovered) | function | ×1 | ×1 | Reports from a side panel whether something covers the view `id` docked in it. | `src/frontend/components/ui/snap-view/content.ts:48-54` |
| [`useShownModeKind`](snap-view/sidebarTools.ts.md#interface-useShownModeKind) | function | ×1 | ×1 | The mode in the sidebar, null without one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` |
| [`viewTabItem`](snap-view/defineSnapView.ts.md#interface-viewTabItem) | function | ×1 | ×1 | What a tab shows for the view, null for one only its own tab renders. | `src/frontend/components/ui/snap-view/defineSnapView.ts:54-58` |
| [`watchOpenViews`](snap-view/openViews.ts.md#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:315-333` |

**`showContent`** · `src/frontend/components/ui/snap-view/content.ts:17-19` · function · ×12 files · ×14 uses

```ts
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string
```

Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without a tab. Returns the view's id.

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:48-51` · function · ×11 files · ×24 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:249-253` · function · ×8 files · ×10 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:54` · constant · ×7 files · ×13 uses

```ts
export const openViews
```

In stacking order, the last one on top.

**`useIsContentShown`** · `src/frontend/components/ui/snap-view/content.ts:63-72` · function · ×7 files · ×9 uses

```ts
export function useIsContentShown(id: string): boolean
```

Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel.

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:261-265` · function · ×6 files · ×7 uses

```ts
export function closeView(id: string)
```

Close the view wherever it shows; one that its tab renders is only put away.

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:100-105` · function · ×6 files · ×6 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front.

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:19-37` · interface · ×5 files · ×7 uses

```ts
export interface OpenView extends SnapParams
```

**`frontTab`** · `src/frontend/components/ui/snap-view/content.ts:11` · constant · ×5 files · ×7 uses

```ts
export const frontTab
```

Id of the tab in front, null before there is one; set by the app.

**`useShownContent`** · `src/frontend/components/ui/snap-view/content.ts:29-32` · function · ×5 files · ×5 uses

```ts
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null
```

The `path` of `kind` last opened beside the tab in front or in a window, null without one.

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:71-73` · function · ×4 files · ×4 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:61-63` · function · ×4 files · ×5 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

**`useDetachDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:76-121` · function · ×4 files · ×5 uses

```ts
export function useDetachDrag({ subject, id }: { subject: string; id?: string }, onDetach: (rect: SnapRect) => string | null | Promise<string | null>): (event: ReactPointerEvent<HTMLElement>) => void
```

The press handler of a handle that takes a view out of its place. Once it popped free, `onDetach` opens its window at the given place and answers the view's id, null when nothing opened.

- `id` is the open view's, undefined for one that is not open yet
- `subject` names what the handle takes out: another one, or unmounting, ends the drag before that

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:7` · interface · ×3 files · ×4 uses

```ts
export interface SnapRect
```

**`SnapSlot`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` · function · ×3 files · ×9 uses

```tsx
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string })
```

Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over.

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:251-256` · function · ×3 files · ×3 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string, repoIfClosed: string | null = null)
```

Show the tool at `path`: in its window when it has one, else as the mode of the tab in front, for the project `repoIfClosed` when it was not open.

**`returnToDefaultView`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:227-230` · function · ×3 files · ×3 uses

```ts
export function returnToDefaultView()
```

After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the sidebar nothing happens.

**`toggleMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:233-243` · function · ×3 files · ×3 uses

```ts
export function toggleMode(tool: SnapViewKind, { repo = null, isOfRepo = false }: { repo?: string | null; isOfRepo?: boolean } = {})
```

Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. A tool in a window closes, or with `isOfRepo` shows another `repo` first. Without a `repo` it opens only when it has something for the session in front.

**`useOpenItem`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:153-155` · function · ×3 files · ×3 uses

```tsx
export function useOpenItem(): (item: WorkspaceItem, inNewTab?: boolean) => void
```

Shows an item in the tabs, for the content of a view.

**`OwnSnapContent`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` · function · ×2 files · ×6 uses

```tsx
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode })
```

Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.
The tab also renders a `SnapSlot` for the time no frame shows it; `isInFrame` tells whether one does.

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:42` · constant · ×2 files · ×2 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool covers in the left sidebar.

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:40` · constant · ×2 files · ×3 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-28` · interface · ×2 files · ×2 uses

```ts
export interface SnapViewKind
```

**`enterMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:151-166` · function · ×2 files · ×2 uses

```ts
export function enterMode(tool: SnapViewKind, { path = lastToolPath(tool), repo = null, withCompanion = false }: Entering = {})
```

Open the tool in the sidebar as the mode of the tab in front, in place of the mode before.

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:149-155` · function · ×2 files · ×2 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Show the view that tab `owner` renders itself as a window on top. Returns its id.

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:279-282` · function · ×2 files · ×2 uses

```ts
export function floatViewsOfTab(tabId: string)
```

For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it.

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:91-93` · function · ×2 files · ×2 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

**`leaveMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:191-200` · function · ×2 files · ×5 uses

```ts
export function leaveMode(): boolean
```

Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one.

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:144-146` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` that tab `owner` renders itself, open or not.

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:268-270` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

**`uncoverTab`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:219` · constant · ×2 files · ×3 uses

```ts
export const uncoverTab
```

Close what covers the whole tab in front. Tells whether there was anything.

**`useSidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:20-22` · function · ×2 files · ×2 uses

```tsx
export function useSidebarView(): OpenView | null
```

The view docked in the left sidebar, null without one.

**`BarButton`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` · function · ×1 files · ×1 uses

```tsx
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean })
```

**`FRAME_RADIUS_PX`** · `src/frontend/components/ui/snap-view/frame.ts:4` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RADIUS_PX
```

**`FRAME_RESIZE_TICKS`** · `src/frontend/components/ui/snap-view/frame.ts:3` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RESIZE_TICKS
```

SVG path of the resize ticks, in a 16 px box at the bottom right.

**`InSnapBar`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:141-144` · function · ×1 files · ×2 uses

```tsx
export function InSnapBar({ id, children }: { id: string; children: ReactNode })
```

Renders `children` into the bar of the frame view `id` lies in, nothing while it has none.

**`ModeKeys`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:37-73` · function · ×1 files · ×1 uses

```tsx
export function ModeKeys({ isEnabled, repoInFront }: { isEnabled: boolean; repoInFront: () => string | null })
```

`repoInFront` names the checkout of the project in front when no session tells it.

**`OpenItemProvider`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:150` · constant · ×1 files · ×2 uses

```tsx
export const OpenItemProvider
```

Lets `useOpenItem` work in views that fill a tab.

**`SidebarHead`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:25-47` · function · ×1 files · ×1 uses

```tsx
export function SidebarHead({ hasTools, onCollapse }: { hasTools: boolean; onCollapse: () => void })
```

The sidebar's top row. Dragging it takes a docked tool out.

**`SidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:50-65` · function · ×1 files · ×1 uses

```tsx
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void })
```

`view` filling the left sidebar, one that is no tool under a bar of its own with a button for `onCollapse`.

**`SnapContentLayer`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:158-169` · function · ×1 files · ×1 uses

```tsx
export function SnapContentLayer({ onOpenItem = openNothing }: { onOpenItem?: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the views need.

**`SnapControls`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:126-138` · function · ×1 files · ×1 uses

```tsx
export function SnapControls({ id }: { id: string })
```

Where a frame's bar shows the controls of view `id`.

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:10-17` · interface · ×1 files · ×2 uses

```ts
export interface SnapParams
```

What a view shows; one kind shows the same `path` of the same project only once.

**`SnapWindows`** · `src/frontend/components/ui/snap-view/SnapWindows.tsx:201-242` · function · ×1 files · ×1 uses

```tsx
export function SnapWindows({ activeTabId, onOpenAsTab, onDockInSidebar, onDocked }: { activeTabId: string | null; onOpenAsTab: (view: OpenView) => void; onDockInSidebar: (view: OpenView) => void; onDocked?: (view: OpenView) => void })
```

Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDocked` hears of a view docked there or in the sidebar.

**`Stage`** · `src/frontend/components/ui/snap-view/Stage.tsx:32-48` · function · ×1 files · ×2 uses

```tsx
export function Stage({ children }: { children: ReactNode })
```

`children` with the enclosing tab's stage over them. The box around needs a position.

**`TabView`** · `src/frontend/components/ui/snap-view/TabView.tsx:33-38` · function · ×1 files · ×1 uses

```tsx
export function TabView({ item }: { item: WorkspaceItem })
```

**`closePagesOverCompanion`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:178-188` · function · ×1 files · ×1 uses

```ts
export function closePagesOverCompanion(): boolean
```

Close what was opened from the mode over its companion. Tells whether there was anything.

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:285-288` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

For a tab the user closes: closes the views docked in it and its own one.

**`dockInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:130-135` · function · ×1 files · ×1 uses

```ts
export function dockInSidebar(id: string)
```

Show the open view in the left sidebar. A tool there closes; any other view is covered by a tool and floats again for another view.

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:171-177` · function · ×1 files · ×1 uses

```ts
export function dockView(id: string, dock: string, { isCovering = false } = {})
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again or, with `isCovering`, returns once this one leaves.

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:165-168` · function · ×1 files · ×2 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

**`isContentInSight`** · `src/frontend/components/ui/snap-view/content.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function isContentInSight({ kind }: SnapViewKind): boolean
```

Whether a view of `kind` can be seen beside the tab in front.

**`isCoveredInSidebar`** · `src/frontend/components/ui/snap-view/openViews.ts:57-59` · function · ×1 files · ×2 uses

```ts
export function isCoveredInSidebar(view: OpenView): boolean
```

Whether a tool took the view's place in the left sidebar.

**`isInWindow`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:17-21` · function · ×1 files · ×1 uses

```tsx
export function isInWindow(target: EventTarget | null): boolean
```

Whether `target` lies in a floating window, whose Escape is its own.

**`isModeOpen`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:175` · constant · ×1 files · ×1 uses

```ts
export const isModeOpen
```

**`lastModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:79` · constant · ×1 files · ×1 uses

```ts
export const lastModeRepo
```

The checkout a mode was last opened for, null before the first.

**`modeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:76` · constant · ×1 files · ×2 uses

```ts
export const modeRepo
```

`useModeRepo` outside of rendering.

**`openView`** · `src/frontend/components/ui/snap-view/openViews.ts:131-141` · function · ×1 files · ×1 uses

```ts
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string
```

Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the `repo` given. Returns its id.

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:291-297` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:273-276` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give tab `owner` its own view back when that was closed; one still in a window or panel stays there.

**`showOwnBeside`** · `src/frontend/components/ui/snap-view/openViews.ts:199-206` · function · ×1 files · ×1 uses

```ts
export function showOwnBeside(kind: string, params: SnapParams, tabId: string)
```

Show the view of `kind` that tab `tabId` has for itself in front in its side panel; other tabs keep theirs. An open window stays one.

**`showStage`** · `src/frontend/components/ui/snap-view/content.ts:22-26` · function · ×1 files · ×3 uses

```ts
export function showStage({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">)
```

Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab.

**`sidebarToolKinds`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function sidebarToolKinds(): SnapViewKind[]
```

The kinds with a `sidebarTool`, in the order of their buttons.

**`stepOutOfMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:222-224` · function · ×1 files · ×1 uses

```ts
export function stepOutOfMode(): boolean
```

Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then the mode. Tells whether there was one.

**`stepOutOfTab`** · `src/frontend/components/ui/snap-view/content.ts:14` · constant · ×1 files · ×2 uses

```ts
export const stepOutOfTab
```

One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open.

**`useFrontContent`** · `src/frontend/components/ui/snap-view/content.ts:38-45` · function · ×1 files · ×1 uses

```ts
export function useFrontContent(kinds: readonly string[]): OpenView | null
```

The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any.

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:95-97` · function · ×1 files · ×1 uses

```ts
export function useIsInSidebar(id: string): boolean
```

**`useModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function useModeRepo(kind: string): string | null
```

The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front.

**`useReportCovered`** · `src/frontend/components/ui/snap-view/content.ts:48-54` · function · ×1 files · ×1 uses

```ts
export function useReportCovered(id: string, isCovered: boolean)
```

Reports from a side panel whether something covers the view `id` docked in it.

**`useShownModeKind`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function useShownModeKind(): string | null
```

The mode in the sidebar, null without one.

**`viewTabItem`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:54-58` · function · ×1 files · ×1 uses

```ts
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null
```

What a tab shows for the view, null for one only its own tab renders.

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:315-333` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name
