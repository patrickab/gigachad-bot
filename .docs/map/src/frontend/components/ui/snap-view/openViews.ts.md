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
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/detachDrag.ts`](detachDrag.ts.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](magnet.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenView`](#interface-OpenView) | interface | ×8 | ×15 |  | `src/frontend/components/ui/snap-view/openViews.ts:20-32` |
| [`openViews`](#interface-openViews) | constant | ×8 | ×12 |  | `src/frontend/components/ui/snap-view/openViews.ts:48` |
| [`SnapRect`](#interface-SnapRect) | interface | ×6 | ×26 |  | `src/frontend/components/ui/snap-view/openViews.ts:10` |
| [`closeView`](#interface-closeView) | function | ×4 | ×4 | Close the view's window or panel; what it shows stays. | `src/frontend/components/ui/snap-view/openViews.ts:143-145` |
| [`navigateView`](#interface-navigateView) | function | ×3 | ×4 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:133-135` |
| [`placeView`](#interface-placeView) | function | ×3 | ×5 | Put the window on top, optionally at a new place. | `src/frontend/components/ui/snap-view/openViews.ts:127-130` |
| [`SIDEBAR_DOCK`](#interface-SIDEBAR_DOCK) | constant | ×2 | ×3 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:35` |
| [`SnapParams`](#interface-SnapParams) | interface | ×2 | ×5 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:13-18` |
| [`dockView`](#interface-dockView) | function | ×2 | ×3 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:118-124` |
| [`floatView`](#interface-floatView) | function | ×2 | ×4 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:112-115` |
| [`floatViewsOfTab`](#interface-floatViewsOfTab) | function | ×2 | ×2 | Show the views docked in tab `tabId` as windows, for one that goes without the user closing it; its own view goes with… | `src/frontend/components/ui/snap-view/openViews.ts:159-162` |
| [`ownedViewId`](#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:91-93` |
| [`returnView`](#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:148-150` |
| [`MIN_VIEW_SIZE`](#interface-MIN_VIEW_SIZE) | constant | ×1 | ×2 |  | `src/frontend/components/ui/snap-view/openViews.ts:41` |
| [`PUT_AWAY`](#interface-PUT_AWAY) | constant | ×1 | ×1 | `dockedIn` of a tab's own view that shows nowhere: closing it would lose what the tab holds in it, e.g. unsaved text. | `src/frontend/components/ui/snap-view/openViews.ts:37` |
| [`closeViewsOfTab`](#interface-closeViewsOfTab) | function | ×1 | ×1 | Close the views docked in tab `tabId` and its own one, for a tab the user closes. | `src/frontend/components/ui/snap-view/openViews.ts:165-168` |
| [`findView`](#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:68-70` |
| [`floatOwnView`](#interface-floatOwnView) | function | ×1 | ×1 | Take the view tab `owner` renders itself out of it into a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:96-102` |
| [`floatingRect`](#interface-floatingRect) | function | ×1 | ×1 | Where the window of the view `id` opens: its last place, or a new one for a view that is not open. | `src/frontend/components/ui/snap-view/openViews.ts:73-76` |
| [`openView`](#interface-openView) | function | ×1 | ×1 | Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:79-88` |
| [`relocateViewProject`](#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:171-177` |
| [`returnClosedView`](#interface-returnClosedView) | function | ×1 | ×2 | Give the view tab `owner` renders itself back to it when its window was closed; one still in a window or panel stays… | `src/frontend/components/ui/snap-view/openViews.ts:153-156` |
| [`watchOpenViews`](#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:195-213` |

<a id="interface-OpenView"></a>

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:20-32` · interface · ×8 files · ×15 uses

```ts
export interface OpenView extends SnapParams
```

<a id="interface-openViews"></a>

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:48` · constant · ×8 files · ×12 uses

```ts
export const openViews
```

<a id="interface-SnapRect"></a>

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:10` · interface · ×6 files · ×26 uses

```ts
export interface SnapRect
```

<a id="interface-closeView"></a>

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:143-145` · function · ×4 files · ×4 uses

```ts
export function closeView(id: string)
```

Close the view's window or panel; what it shows stays.

<a id="interface-navigateView"></a>

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:133-135` · function · ×3 files · ×4 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

<a id="interface-placeView"></a>

**`placeView`** · `src/frontend/components/ui/snap-view/openViews.ts:127-130` · function · ×3 files · ×5 uses

```ts
export function placeView(id: string, rect?: SnapRect)
```

Put the window on top, optionally at a new place.

<a id="interface-SIDEBAR_DOCK"></a>

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:35` · constant · ×2 files · ×3 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

<a id="interface-SnapParams"></a>

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:13-18` · interface · ×2 files · ×5 uses

```ts
export interface SnapParams
```

What a view shows; one kind shows the same `path` of the same project only once.

<a id="interface-dockView"></a>

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:118-124` · function · ×2 files · ×3 uses

```ts
export function dockView(id: string, dock: string)
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again.

<a id="interface-floatView"></a>

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:112-115` · function · ×2 files · ×4 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

<a id="interface-floatViewsOfTab"></a>

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:159-162` · function · ×2 files · ×2 uses

```ts
export function floatViewsOfTab(tabId: string)
```

Show the views docked in tab `tabId` as windows, for one that goes without the user closing it; its own view goes with it.

<a id="interface-ownedViewId"></a>

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:91-93` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` tab `owner` renders itself, open or not.

<a id="interface-returnView"></a>

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:148-150` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

<a id="interface-MIN_VIEW_SIZE"></a>

**`MIN_VIEW_SIZE`** · `src/frontend/components/ui/snap-view/openViews.ts:41` · constant · ×1 files · ×2 uses

```ts
export const MIN_VIEW_SIZE
```

<a id="interface-PUT_AWAY"></a>

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:37` · constant · ×1 files · ×1 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a tab's own view that shows nowhere: closing it would lose what the tab holds in it, e.g. unsaved text.

<a id="interface-closeViewsOfTab"></a>

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:165-168` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

Close the views docked in tab `tabId` and its own one, for a tab the user closes.

<a id="interface-findView"></a>

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:68-70` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

<a id="interface-floatOwnView"></a>

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:96-102` · function · ×1 files · ×1 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Take the view tab `owner` renders itself out of it into a window on top. Returns its id.

<a id="interface-floatingRect"></a>

**`floatingRect`** · `src/frontend/components/ui/snap-view/openViews.ts:73-76` · function · ×1 files · ×1 uses

```ts
export function floatingRect(id: string | undefined): SnapRect
```

Where the window of the view `id` opens: its last place, or a new one for a view that is not open.

<a id="interface-openView"></a>

**`openView`** · `src/frontend/components/ui/snap-view/openViews.ts:79-88` · function · ×1 files · ×1 uses

```ts
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string
```

Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. Returns its id.

<a id="interface-relocateViewProject"></a>

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:171-177` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

<a id="interface-returnClosedView"></a>

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:153-156` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give the view tab `owner` renders itself back to it when its window was closed; one still in a window or panel stays there.

<a id="interface-watchOpenViews"></a>

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:195-213` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name
