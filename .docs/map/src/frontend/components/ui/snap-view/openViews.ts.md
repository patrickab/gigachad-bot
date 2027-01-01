# `src/frontend/components/ui/snap-view/openViews.ts`

Keeps which views are open beside the tabs, floating or docked, across reloads of the browser tab.

Consumes:
- Session storage and the data layer's file move notices

Provides:
- Opening, floating, docking, returning and closing views, in stacking order

State:
- A module store, saved in sessionStorage

Facts:
- Unavailable session storage leaves the windows only until the reload

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/CanvasLedge.tsx`](../../../app/_components/CanvasLedge.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/Ledge.tsx`](Ledge.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](Stage.tsx.md)
- [`src/frontend/components/ui/snap-view/TabView.tsx`](TabView.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](magnet.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../../../features/factory/snapAgentView.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/factory/FactoryPage.tsx`](../../../features/pi/factory/FactoryPage.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../../../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openViews`](#interface-openViews) | constant | ×14 | ×39 | In stacking order, the last one on top. | `src/frontend/components/ui/snap-view/openViews.ts:54` |
| [`OpenView`](#interface-OpenView) | interface | ×13 | ×23 |  | `src/frontend/components/ui/snap-view/openViews.ts:19-37` |
| [`closeView`](#interface-closeView) | function | ×10 | ×16 | Close the view wherever it shows; one that its tab renders is only put away. | `src/frontend/components/ui/snap-view/openViews.ts:261-265` |
| [`SnapRect`](#interface-SnapRect) | interface | ×9 | ×29 |  | `src/frontend/components/ui/snap-view/openViews.ts:7` |
| [`navigateView`](#interface-navigateView) | function | ×9 | ×14 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:249-253` |
| [`SIDEBAR_DOCK`](#interface-SIDEBAR_DOCK) | constant | ×5 | ×13 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:40` |
| [`placeView`](#interface-placeView) | function | ×4 | ×7 | Put the window on top, optionally at a new place. | `src/frontend/components/ui/snap-view/openViews.ts:229-232` |
| [`SnapParams`](#interface-SnapParams) | interface | ×3 | ×8 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:10-17` |
| [`dockView`](#interface-dockView) | function | ×3 | ×4 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:171-177` |
| [`floatView`](#interface-floatView) | function | ×3 | ×8 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:165-168` |
| [`floatViewsOfTab`](#interface-floatViewsOfTab) | function | ×3 | ×3 | For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it. | `src/frontend/components/ui/snap-view/openViews.ts:279-282` |
| [`openView`](#interface-openView) | function | ×3 | ×4 | Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the… | `src/frontend/components/ui/snap-view/openViews.ts:131-141` |
| [`PUT_AWAY`](#interface-PUT_AWAY) | constant | ×2 | ×2 | `dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool… | `src/frontend/components/ui/snap-view/openViews.ts:42` |
| [`floatOwnView`](#interface-floatOwnView) | function | ×2 | ×2 | Show the view that tab `owner` renders itself as a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:149-155` |
| [`leavingStages`](#interface-leavingStages) | constant | ×2 | ×2 | Stages that were closed and still slide away, whose content stays until then. | `src/frontend/components/ui/snap-view/openViews.ts:68` |
| [`ownedViewId`](#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` that tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:144-146` |
| [`returnView`](#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:268-270` |
| [`tabViewId`](#interface-tabViewId) | function | ×2 | ×2 | Id of the view that fills tab `tabId`. | `src/frontend/components/ui/snap-view/openViews.ts:238-240` |
| [`MIN_VIEW_SIZE`](#interface-MIN_VIEW_SIZE) | constant | ×1 | ×2 |  | `src/frontend/components/ui/snap-view/openViews.ts:46` |
| [`closeModeViews`](#interface-closeModeViews) | function | ×1 | ×1 | Close what was opened from the mode `kind` in tab `tabId`, in one step. | `src/frontend/components/ui/snap-view/openViews.ts:224-226` |
| [`closeViewsOfTab`](#interface-closeViewsOfTab) | function | ×1 | ×1 | For a tab the user closes: closes the views docked in it and its own one. | `src/frontend/components/ui/snap-view/openViews.ts:285-288` |
| [`endLeavingStage`](#interface-endLeavingStage) | function | ×1 | ×1 | Forget the closed stage of tab `tabId`, which slid away. | `src/frontend/components/ui/snap-view/openViews.ts:73-75` |
| [`findView`](#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:114-116` |
| [`floatingRect`](#interface-floatingRect) | function | ×1 | ×1 | Where the window of the view `id` opens: its last place, or a new one for a view that is not open. | `src/frontend/components/ui/snap-view/openViews.ts:125-128` |
| [`holdLeavingStages`](#interface-holdLeavingStages) | function | ×1 | ×1 | Keep closed stages of tab `tabId` until `endLeavingStage`, for as long as the returned function did not run. | `src/frontend/components/ui/snap-view/openViews.ts:78-84` |
| [`holdTabView`](#interface-holdTabView) | function | ×1 | ×1 | Let `navigateView` and `closeView` reach the view that fills a tab until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:243-246` |
| [`isCoveredInSidebar`](#interface-isCoveredInSidebar) | function | ×1 | ×1 | Whether a tool took the view's place in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:57-59` |
| [`relocateViewProject`](#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:291-297` |
| [`returnClosedView`](#interface-returnClosedView) | function | ×1 | ×2 | Give tab `owner` its own view back when that was closed; one still in a window or panel stays there. | `src/frontend/components/ui/snap-view/openViews.ts:273-276` |
| [`showBeside`](#interface-showBeside) | function | ×1 | ×2 | Show a view of `kind` in front in the side panel of tab `tabId`, or as a window for null. Returns its id. An open… | `src/frontend/components/ui/snap-view/openViews.ts:183-196` |
| [`showOnStage`](#interface-showOnStage) | function | ×1 | ×1 | Fill the middle of tab `tabId` with a view of `kind`, in place of the one there before. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:214-221` |
| [`showOwnBeside`](#interface-showOwnBeside) | function | ×1 | ×1 | Show the view of `kind` that tab `tabId` has for itself in front in its side panel; other tabs keep theirs. An open… | `src/frontend/components/ui/snap-view/openViews.ts:199-206` |
| [`watchOpenViews`](#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:315-333` |

<a id="interface-openViews"></a>

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:54` · constant · ×14 files · ×39 uses

```ts
export const openViews
```

In stacking order, the last one on top.

<a id="interface-OpenView"></a>

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:19-37` · interface · ×13 files · ×23 uses

```ts
export interface OpenView extends SnapParams
```

<a id="interface-closeView"></a>

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:261-265` · function · ×10 files · ×16 uses

```ts
export function closeView(id: string)
```

Close the view wherever it shows; one that its tab renders is only put away.

<a id="interface-SnapRect"></a>

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:7` · interface · ×9 files · ×29 uses

```ts
export interface SnapRect
```

<a id="interface-navigateView"></a>

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:249-253` · function · ×9 files · ×14 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

<a id="interface-SIDEBAR_DOCK"></a>

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:40` · constant · ×5 files · ×13 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

<a id="interface-placeView"></a>

**`placeView`** · `src/frontend/components/ui/snap-view/openViews.ts:229-232` · function · ×4 files · ×7 uses

```ts
export function placeView(id: string, rect?: SnapRect)
```

Put the window on top, optionally at a new place.

<a id="interface-SnapParams"></a>

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:10-17` · interface · ×3 files · ×8 uses

```ts
export interface SnapParams
```

What a view shows; one kind shows the same `path` of the same project only once.

<a id="interface-dockView"></a>

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:171-177` · function · ×3 files · ×4 uses

```ts
export function dockView(id: string, dock: string, { isCovering = false } = {})
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again or, with `isCovering`, returns once this one leaves.

<a id="interface-floatView"></a>

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:165-168` · function · ×3 files · ×8 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

<a id="interface-floatViewsOfTab"></a>

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:279-282` · function · ×3 files · ×3 uses

```ts
export function floatViewsOfTab(tabId: string)
```

For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it.

<a id="interface-openView"></a>

**`openView`** · `src/frontend/components/ui/snap-view/openViews.ts:131-141` · function · ×3 files · ×4 uses

```ts
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string
```

Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the `repo` given. Returns its id.

<a id="interface-PUT_AWAY"></a>

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:42` · constant · ×2 files · ×2 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool covers in the left sidebar.

<a id="interface-floatOwnView"></a>

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:149-155` · function · ×2 files · ×2 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Show the view that tab `owner` renders itself as a window on top. Returns its id.

<a id="interface-leavingStages"></a>

**`leavingStages`** · `src/frontend/components/ui/snap-view/openViews.ts:68` · constant · ×2 files · ×2 uses

```ts
export const leavingStages
```

Stages that were closed and still slide away, whose content stays until then.

<a id="interface-ownedViewId"></a>

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:144-146` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` that tab `owner` renders itself, open or not.

<a id="interface-returnView"></a>

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:268-270` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

<a id="interface-tabViewId"></a>

**`tabViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:238-240` · function · ×2 files · ×2 uses

```ts
export function tabViewId(tabId: string): string
```

Id of the view that fills tab `tabId`.

<a id="interface-MIN_VIEW_SIZE"></a>

**`MIN_VIEW_SIZE`** · `src/frontend/components/ui/snap-view/openViews.ts:46` · constant · ×1 files · ×2 uses

```ts
export const MIN_VIEW_SIZE
```

<a id="interface-closeModeViews"></a>

**`closeModeViews`** · `src/frontend/components/ui/snap-view/openViews.ts:224-226` · function · ×1 files · ×1 uses

```ts
export function closeModeViews(kind: string, tabId: string)
```

Close what was opened from the mode `kind` in tab `tabId`, in one step.

<a id="interface-closeViewsOfTab"></a>

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:285-288` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

For a tab the user closes: closes the views docked in it and its own one.

<a id="interface-endLeavingStage"></a>

**`endLeavingStage`** · `src/frontend/components/ui/snap-view/openViews.ts:73-75` · function · ×1 files · ×1 uses

```ts
export function endLeavingStage(tabId: string)
```

Forget the closed stage of tab `tabId`, which slid away.

<a id="interface-findView"></a>

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

<a id="interface-floatingRect"></a>

**`floatingRect`** · `src/frontend/components/ui/snap-view/openViews.ts:125-128` · function · ×1 files · ×1 uses

```ts
export function floatingRect(id: string | undefined): SnapRect
```

Where the window of the view `id` opens: its last place, or a new one for a view that is not open.

<a id="interface-holdLeavingStages"></a>

**`holdLeavingStages`** · `src/frontend/components/ui/snap-view/openViews.ts:78-84` · function · ×1 files · ×1 uses

```ts
export function holdLeavingStages(tabId: string): () => void
```

Keep closed stages of tab `tabId` until `endLeavingStage`, for as long as the returned function did not run.

<a id="interface-holdTabView"></a>

**`holdTabView`** · `src/frontend/components/ui/snap-view/openViews.ts:243-246` · function · ×1 files · ×1 uses

```ts
export function holdTabView(id: string, actions: TabViewActions): () => void
```

Let `navigateView` and `closeView` reach the view that fills a tab until the returned function runs.

<a id="interface-isCoveredInSidebar"></a>

**`isCoveredInSidebar`** · `src/frontend/components/ui/snap-view/openViews.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function isCoveredInSidebar(view: OpenView): boolean
```

Whether a tool took the view's place in the left sidebar.

<a id="interface-relocateViewProject"></a>

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:291-297` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

<a id="interface-returnClosedView"></a>

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:273-276` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give tab `owner` its own view back when that was closed; one still in a window or panel stays there.

<a id="interface-showBeside"></a>

**`showBeside`** · `src/frontend/components/ui/snap-view/openViews.ts:183-196` · function · ×1 files · ×2 uses

```ts
export function showBeside(kind: string, params: SnapParams, tabId: string | null): string
```

Show a view of `kind` in front in the side panel of tab `tabId`, or as a window for null. Returns its id.
An open window stays one; a newly opened view replaces the last preview of its kind there.

<a id="interface-showOnStage"></a>

**`showOnStage`** · `src/frontend/components/ui/snap-view/openViews.ts:214-221` · function · ×1 files · ×1 uses

```ts
export function showOnStage(kind: string, params: SnapParams, tabId: string): string
```

Fill the middle of tab `tabId` with a view of `kind`, in place of the one there before. Returns its id.

<a id="interface-showOwnBeside"></a>

**`showOwnBeside`** · `src/frontend/components/ui/snap-view/openViews.ts:199-206` · function · ×1 files · ×1 uses

```ts
export function showOwnBeside(kind: string, params: SnapParams, tabId: string)
```

Show the view of `kind` that tab `tabId` has for itself in front in its side panel; other tabs keep theirs. An open window stays one.

<a id="interface-watchOpenViews"></a>

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:315-333` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name
