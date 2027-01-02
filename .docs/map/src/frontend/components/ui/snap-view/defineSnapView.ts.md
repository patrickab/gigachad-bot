# `src/frontend/components/ui/snap-view/defineSnapView.ts`

Registry of view kinds that float, dock or fill a tab, through which a feature defines and opens its view.

A feature describes its view once here, and windows, the sidebar, the side panel and tabs then show it from that definition. A kind with a sidebar tool is a mode with its own list in the left sidebar.

Consumes:
- The open views registry, to open a view and to close it

Provides:
- Definition and lookup of a view kind and opening it as a window
- The tab item of a view: the kind's own, else a `view` item when it can render, else none
- The kinds that are sidebar tools, in button order, each scoped to a project, the settings menu or a session's composer
- Closing a view through its kind's optional `save`: it stays when the save answers false, or when the view is gone or shows another path by the time the save ends

Invariants:
- A kind name is unique and stable, as it is stored with every open view
- Every definition is imported at app start, or a reload cannot restore its views

State:
- The defined kinds, in a module map

Facts:
- `closeSavedView` awaits nothing for a kind without `save`, so such a view closes within the click
- `showsFile: false` must be set where a view's path is no file, else moved and deleted files are matched against it

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/Stage.tsx`](Stage.tsx.md)
- [`src/frontend/components/ui/snap-view/TabView.tsx`](TabView.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../../../features/factory/snapAgentView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/navigation/SidebarToggleButton.tsx`](../../../features/navigation/SidebarToggleButton.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryPage.tsx`](../../../features/pi/factory/snapFactoryPage.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../../../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/plugins/snapPluginView.tsx`](../../../features/plugins/snapPluginView.tsx.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`defineSnapView`](#interface-defineSnapView) | function | ×11 | ×24 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:48-51` |
| [`snapViewKind`](#interface-snapViewKind) | function | ×11 | ×17 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:74-76` |
| [`SnapViewKind`](#interface-SnapViewKind) | interface | ×7 | ×15 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-30` |
| [`openSnapView`](#interface-openSnapView) | function | ×4 | ×4 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:84-86` |
| [`closeSavedView`](#interface-closeSavedView) | function | ×3 | ×3 | Close the view once its kind saved it, then call `onClosed`. It stays when the save is refused or it shows something… | `src/frontend/components/ui/snap-view/defineSnapView.ts:54-64` |
| [`sidebarToolKinds`](#interface-sidebarToolKinds) | function | ×3 | ×3 | The kinds with a `sidebarTool`, in the order of their buttons. | `src/frontend/components/ui/snap-view/defineSnapView.ts:79-81` |
| [`viewTabItem`](#interface-viewTabItem) | function | ×3 | ×3 | What a tab shows for the view, null for one only its own tab renders. | `src/frontend/components/ui/snap-view/defineSnapView.ts:67-71` |
| [`SidebarTool`](#interface-SidebarTool) | interface | ×0 | ×0 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:32-44` |

<a id="interface-defineSnapView"></a>

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:48-51` · function · ×11 files · ×24 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```

<a id="interface-snapViewKind"></a>

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:74-76` · function · ×11 files · ×17 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

<a id="interface-SnapViewKind"></a>

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-30` · interface · ×7 files · ×15 uses

```ts
export interface SnapViewKind
```

<a id="interface-openSnapView"></a>

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:84-86` · function · ×4 files · ×4 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

<a id="interface-closeSavedView"></a>

**`closeSavedView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:54-64` · function · ×3 files · ×3 uses

```ts
export async function closeSavedView(view: OpenView, kind: SnapViewKind, onClosed?: () => void): Promise<void>
```

Close the view once its kind saved it, then call `onClosed`. It stays when the save is refused or it shows something else by then.

<a id="interface-sidebarToolKinds"></a>

**`sidebarToolKinds`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:79-81` · function · ×3 files · ×3 uses

```ts
export function sidebarToolKinds(): SnapViewKind[]
```

The kinds with a `sidebarTool`, in the order of their buttons.

<a id="interface-viewTabItem"></a>

**`viewTabItem`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:67-71` · function · ×3 files · ×3 uses

```ts
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null
```

What a tab shows for the view, null for one only its own tab renders.

<a id="interface-SidebarTool"></a>

**`SidebarTool`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:32-44` · interface · ×0 files · ×0 uses

```ts
export interface SidebarTool
```
