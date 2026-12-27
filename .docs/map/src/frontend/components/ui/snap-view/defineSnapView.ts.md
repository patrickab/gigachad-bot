# `src/frontend/components/ui/snap-view/defineSnapView.ts`

The kinds of views that float and snap: a feature describes its view once with `defineSnapView` and opens it anywhere…

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapBar.tsx`](SnapBar.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/TabView.tsx`](TabView.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](sidebarTools.ts.md)
- [`src/frontend/features/editor/DockedViews.tsx`](../../../features/editor/DockedViews.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../../../features/factory/snapAgentView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/plugins/snapPluginView.tsx`](../../../features/plugins/snapPluginView.tsx.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`defineSnapView`](#interface-defineSnapView) | function | ×9 | ×19 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:37-40` |
| [`SnapViewKind`](#interface-SnapViewKind) | interface | ×8 | ×13 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-26` |
| [`snapViewKind`](#interface-snapViewKind) | function | ×8 | ×11 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:50-52` |
| [`openSnapView`](#interface-openSnapView) | function | ×4 | ×4 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:60-62` |
| [`viewTabItem`](#interface-viewTabItem) | function | ×2 | ×2 | What a tab shows for the view, null for one only its own tab renders. | `src/frontend/components/ui/snap-view/defineSnapView.ts:43-47` |
| [`SidebarTool`](#interface-SidebarTool) | interface | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:28-33` |
| [`sidebarToolKinds`](#interface-sidebarToolKinds) | function | ×1 | ×1 | The kinds with a button in the sidebar's head, in their order. | `src/frontend/components/ui/snap-view/defineSnapView.ts:55-57` |

<a id="interface-defineSnapView"></a>

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:37-40` · function · ×9 files · ×19 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```

<a id="interface-SnapViewKind"></a>

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-26` · interface · ×8 files · ×13 uses

```ts
export interface SnapViewKind
```

<a id="interface-snapViewKind"></a>

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:50-52` · function · ×8 files · ×11 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

<a id="interface-openSnapView"></a>

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:60-62` · function · ×4 files · ×4 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

<a id="interface-viewTabItem"></a>

**`viewTabItem`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:43-47` · function · ×2 files · ×2 uses

```ts
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null
```

What a tab shows for the view, null for one only its own tab renders.

<a id="interface-SidebarTool"></a>

**`SidebarTool`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:28-33` · interface · ×1 files · ×1 uses

```ts
export interface SidebarTool
```

<a id="interface-sidebarToolKinds"></a>

**`sidebarToolKinds`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:55-57` · function · ×1 files · ×1 uses

```ts
export function sidebarToolKinds(): SnapViewKind[]
```

The kinds with a button in the sidebar's head, in their order.
