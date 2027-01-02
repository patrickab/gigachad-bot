# `src/frontend/components/ui/snap-view/openViews.ts`

Keeps which views are open beside the tabs, floating or docked, across reloads and restarts of the native app.

A view is a piece of content shown outside its tab's main surface: a floating window, a tab's side panel or middle, or the left sidebar. This registry is what the windows, panels and sidebar draw from and what buttons and tools change.

Consumes:
- The per-window session state storage, which is per browser tab in a browser and lasting in the native app
- The data layer's notices of moved and removed files

Provides:
- Opening, floating, docking, staging, returning and closing views, in stacking order
- A view a tab renders itself is only put away on closing, so that it keeps e.g. unsaved text
- A view a tool covers in the left sidebar returns once the sidebar is free
- Open views follow a renamed file or project, and a view of a removed file closes

State:
- A module store, written to session state under `gigachad:snap-views` on each change

Facts:
- Where storage is unavailable or full the views last only until the reload
- Saved views are restored only when `watchOpenViews` runs and no view is open yet
- A view newly opened beside a tab is a preview, which the next one of its kind there replaces

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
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
| [`openViews`](#interface-openViews) | constant | ×15 | ×39 | In stacking order, the last one on top. | `src/frontend/components/ui/snap-view/openViews.ts:55` |
| [`OpenView`](#interface-OpenView) | interface | ×13 | ×25 |  | `src/frontend/components/ui/snap-view/openViews.ts:20-38` |
| [`SnapRect`](#interface-SnapRect) | interface | ×8 | ×27 |  | `src/frontend/components/ui/snap-view/openViews.ts:8` |
| [`closeView`](#interface-closeView) | function | ×8 | ×14 | Close the view wherever it shows; one that its tab renders is only put away. | `src/frontend/components/ui/snap-view/openViews.ts:258-262` |
| [`navigateView`](#interface-navigateView) | function | ×8 | ×10 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:246-250` |
| [`SIDEBAR_DOCK`](#interface-SIDEBAR_DOCK) | constant | ×5 | ×13 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:41` |
| [`floatView`](#interface-floatView) | function | ×4 | ×7 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:162-165` |
| [`PUT_AWAY`](#interface-PUT_AWAY) | constant | ×3 | ×3 | `dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool… | `src/frontend/components/ui/snap-view/openViews.ts:43` |
| [`SnapParams`](#interface-SnapParams) | interface | ×3 | ×10 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:11-18` |
| [`dockView`](#interface-dockView) | function | ×3 | ×5 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:168-174` |
| [`floatViewsOfTab`](#interface-floatViewsOfTab) | function | ×3 | ×3 | For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it. | `src/frontend/components/ui/snap-view/openViews.ts:276-279` |
| [`openView`](#interface-openView) | function | ×3 | ×4 | Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the… | `src/frontend/components/ui/snap-view/openViews.ts:128-138` |
| [`placeView`](#interface-placeView) | function | ×3 | ×5 | Put the window on top, optionally at a new place. | `src/frontend/components/ui/snap-view/openViews.ts:226-229` |
| [`leavingStages`](#interface-leavingStages) | constant | ×2 | ×2 | Stages that were closed and still slide away, whose content stays until then. | `src/frontend/components/ui/snap-view/openViews.ts:69` |
| [`ownedViewId`](#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` that tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:141-143` |
| [`returnView`](#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:265-267` |
| [`tabViewId`](#interface-tabViewId) | function | ×2 | ×2 | Id of the view that fills tab `tabId`. | `src/frontend/components/ui/snap-view/openViews.ts:235-237` |
| [`MIN_VIEW_SIZE`](#interface-MIN_VIEW_SIZE) | constant | ×1 | ×2 |  | `src/frontend/components/ui/snap-view/openViews.ts:47` |
| [`closeModeViews`](#interface-closeModeViews) | function | ×1 | ×1 | Close what was opened from the mode `kind` in tab `tabId`, in one step. | `src/frontend/components/ui/snap-view/openViews.ts:221-223` |
| [`closeViewsOfTab`](#interface-closeViewsOfTab) | function | ×1 | ×1 | For a tab the user closes: closes the views docked in it and its own one. | `src/frontend/components/ui/snap-view/openViews.ts:282-285` |
| [`endLeavingStage`](#interface-endLeavingStage) | function | ×1 | ×1 | Forget the closed stage of tab `tabId`, which slid away. | `src/frontend/components/ui/snap-view/openViews.ts:74-76` |
| [`findView`](#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:111-113` |
| [`floatOwnView`](#interface-floatOwnView) | function | ×1 | ×1 | Show the view that tab `owner` renders itself as a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:146-152` |
| [`floatingRect`](#interface-floatingRect) | function | ×1 | ×1 | Where the window of the view `id` opens: its last place, or a new one for a view that is not open. | `src/frontend/components/ui/snap-view/openViews.ts:122-125` |
| [`holdLeavingStages`](#interface-holdLeavingStages) | function | ×1 | ×1 | Keep closed stages of tab `tabId` until `endLeavingStage`, for as long as the returned function did not run. | `src/frontend/components/ui/snap-view/openViews.ts:79-85` |
| [`holdTabView`](#interface-holdTabView) | function | ×1 | ×1 | Let `navigateView` and `closeView` reach the view that fills a tab until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:240-243` |
| [`isCoveredInSidebar`](#interface-isCoveredInSidebar) | function | ×1 | ×1 | Whether a tool took the view's place in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:58-60` |
| [`relocateViewProject`](#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:288-294` |
| [`returnClosedView`](#interface-returnClosedView) | function | ×1 | ×2 | Give tab `owner` its own view back when that was closed; one still in a window or panel stays there. | `src/frontend/components/ui/snap-view/openViews.ts:270-273` |
| [`showBeside`](#interface-showBeside) | function | ×1 | ×2 | Show a view of `kind` in front in the side panel of tab `tabId`, or as a window for null. Returns its id. An open… | `src/frontend/components/ui/snap-view/openViews.ts:180-193` |
| [`showOnStage`](#interface-showOnStage) | function | ×1 | ×1 | Fill the middle of tab `tabId` with a view of `kind`, in place of the one there before. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:211-218` |
| [`showOwnBeside`](#interface-showOwnBeside) | function | ×1 | ×1 | Show the view of `kind` that tab `tabId` has for itself in front in its side panel; other tabs keep theirs. An open… | `src/frontend/components/ui/snap-view/openViews.ts:196-203` |
| [`watchOpenViews`](#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:312-326` |

<a id="interface-openViews"></a>

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:55` · constant · ×15 files · ×39 uses

```ts
export const openViews
```

In stacking order, the last one on top.

<a id="interface-OpenView"></a>

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:20-38` · interface · ×13 files · ×25 uses

```ts
export interface OpenView extends SnapParams
```

<a id="interface-SnapRect"></a>

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:8` · interface · ×8 files · ×27 uses

```ts
export interface SnapRect
```

<a id="interface-closeView"></a>

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:258-262` · function · ×8 files · ×14 uses

```ts
export function closeView(id: string)
```

Close the view wherever it shows; one that its tab renders is only put away.

<a id="interface-navigateView"></a>

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:246-250` · function · ×8 files · ×10 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

<a id="interface-SIDEBAR_DOCK"></a>

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:41` · constant · ×5 files · ×13 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

<a id="interface-floatView"></a>

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:162-165` · function · ×4 files · ×7 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

<a id="interface-PUT_AWAY"></a>

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:43` · constant · ×3 files · ×3 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool covers in the left sidebar.

<a id="interface-SnapParams"></a>

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:11-18` · interface · ×3 files · ×10 uses

```ts
export interface SnapParams
```

What a view shows; one kind shows the same `path` of the same project only once.

<a id="interface-dockView"></a>

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:168-174` · function · ×3 files · ×5 uses

```ts
export function dockView(id: string, dock: string, { isCovering = false } = {})
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again or, with `isCovering`, returns once this one leaves.

<a id="interface-floatViewsOfTab"></a>

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:276-279` · function · ×3 files · ×3 uses

```ts
export function floatViewsOfTab(tabId: string)
```

For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it.

<a id="interface-openView"></a>

**`openView`** · `src/frontend/components/ui/snap-view/openViews.ts:128-138` · function · ×3 files · ×4 uses

```ts
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string
```

Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the `repo` given. Returns its id.

<a id="interface-placeView"></a>

**`placeView`** · `src/frontend/components/ui/snap-view/openViews.ts:226-229` · function · ×3 files · ×5 uses

```ts
export function placeView(id: string, rect?: SnapRect)
```

Put the window on top, optionally at a new place.

<a id="interface-leavingStages"></a>

**`leavingStages`** · `src/frontend/components/ui/snap-view/openViews.ts:69` · constant · ×2 files · ×2 uses

```ts
export const leavingStages
```

Stages that were closed and still slide away, whose content stays until then.

<a id="interface-ownedViewId"></a>

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:141-143` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` that tab `owner` renders itself, open or not.

<a id="interface-returnView"></a>

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:265-267` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

<a id="interface-tabViewId"></a>

**`tabViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:235-237` · function · ×2 files · ×2 uses

```ts
export function tabViewId(tabId: string): string
```

Id of the view that fills tab `tabId`.

<a id="interface-MIN_VIEW_SIZE"></a>

**`MIN_VIEW_SIZE`** · `src/frontend/components/ui/snap-view/openViews.ts:47` · constant · ×1 files · ×2 uses

```ts
export const MIN_VIEW_SIZE
```

<a id="interface-closeModeViews"></a>

**`closeModeViews`** · `src/frontend/components/ui/snap-view/openViews.ts:221-223` · function · ×1 files · ×1 uses

```ts
export function closeModeViews(kind: string, tabId: string)
```

Close what was opened from the mode `kind` in tab `tabId`, in one step.

<a id="interface-closeViewsOfTab"></a>

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:282-285` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

For a tab the user closes: closes the views docked in it and its own one.

<a id="interface-endLeavingStage"></a>

**`endLeavingStage`** · `src/frontend/components/ui/snap-view/openViews.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function endLeavingStage(tabId: string)
```

Forget the closed stage of tab `tabId`, which slid away.

<a id="interface-findView"></a>

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

<a id="interface-floatOwnView"></a>

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:146-152` · function · ×1 files · ×1 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Show the view that tab `owner` renders itself as a window on top. Returns its id.

<a id="interface-floatingRect"></a>

**`floatingRect`** · `src/frontend/components/ui/snap-view/openViews.ts:122-125` · function · ×1 files · ×1 uses

```ts
export function floatingRect(id: string | undefined): SnapRect
```

Where the window of the view `id` opens: its last place, or a new one for a view that is not open.

<a id="interface-holdLeavingStages"></a>

**`holdLeavingStages`** · `src/frontend/components/ui/snap-view/openViews.ts:79-85` · function · ×1 files · ×1 uses

```ts
export function holdLeavingStages(tabId: string): () => void
```

Keep closed stages of tab `tabId` until `endLeavingStage`, for as long as the returned function did not run.

<a id="interface-holdTabView"></a>

**`holdTabView`** · `src/frontend/components/ui/snap-view/openViews.ts:240-243` · function · ×1 files · ×1 uses

```ts
export function holdTabView(id: string, actions: TabViewActions): () => void
```

Let `navigateView` and `closeView` reach the view that fills a tab until the returned function runs.

<a id="interface-isCoveredInSidebar"></a>

**`isCoveredInSidebar`** · `src/frontend/components/ui/snap-view/openViews.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function isCoveredInSidebar(view: OpenView): boolean
```

Whether a tool took the view's place in the left sidebar.

<a id="interface-relocateViewProject"></a>

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:288-294` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

<a id="interface-returnClosedView"></a>

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:270-273` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give tab `owner` its own view back when that was closed; one still in a window or panel stays there.

<a id="interface-showBeside"></a>

**`showBeside`** · `src/frontend/components/ui/snap-view/openViews.ts:180-193` · function · ×1 files · ×2 uses

```ts
export function showBeside(kind: string, params: SnapParams, tabId: string | null): string
```

Show a view of `kind` in front in the side panel of tab `tabId`, or as a window for null. Returns its id.
An open window stays one; a newly opened view replaces the last preview of its kind there.

<a id="interface-showOnStage"></a>

**`showOnStage`** · `src/frontend/components/ui/snap-view/openViews.ts:211-218` · function · ×1 files · ×1 uses

```ts
export function showOnStage(kind: string, params: SnapParams, tabId: string): string
```

Fill the middle of tab `tabId` with a view of `kind`, in place of the one there before. Returns its id.

<a id="interface-showOwnBeside"></a>

**`showOwnBeside`** · `src/frontend/components/ui/snap-view/openViews.ts:196-203` · function · ×1 files · ×1 uses

```ts
export function showOwnBeside(kind: string, params: SnapParams, tabId: string)
```

Show the view of `kind` that tab `tabId` has for itself in front in its side panel; other tabs keep theirs. An open window stays one.

<a id="interface-watchOpenViews"></a>

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:312-326` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name
