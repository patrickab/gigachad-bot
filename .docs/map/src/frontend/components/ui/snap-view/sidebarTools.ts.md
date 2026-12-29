# `src/frontend/components/ui/snap-view/sidebarTools.ts`

Opens, closes and places the left sidebar's tools, such as memory, each at most once.

Consumes:
- The view kinds with a sidebar tool, the open views registry and the sidebar takeover

Provides:
- Toggling a tool by button or shortcut, opening it at a path, docking a view in the sidebar and whether a tool can be seen

State:
- Each tool's last path and how to restore the sidebar after a shortcut, in module variables that a reload forgets

Facts:
- A docked tool closes when another view takes the sidebar; any other view floats again
- A shortcut also opens a shut or covered sidebar, and closing the tool puts that back

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/SidebarTakeover.tsx`](../SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsToolShown`](#interface-useIsToolShown) | function | ×5 | ×5 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:27-32` |
| [`isSidebarTool`](#interface-isSidebarTool) | function | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:18-20` |
| [`openSidebarTool`](#interface-openSidebarTool) | function | ×2 | ×2 | Show the tool at `path`: in its window when it has one, else in the sidebar, which it opens. | `src/frontend/components/ui/snap-view/sidebarTools.ts:72-80` |
| [`dockInSidebar`](#interface-dockInSidebar) | function | ×1 | ×1 | Show the open view in the left sidebar. A tool there closes, any other view floats again. | `src/frontend/components/ui/snap-view/sidebarTools.ts:54-59` |
| [`toggleSidebarTool`](#interface-toggleSidebarTool) | function | ×1 | ×1 | Open the tool in the sidebar, or close it wherever it is open. | `src/frontend/components/ui/snap-view/sidebarTools.ts:62-69` |
| [`toggleToolByKey`](#interface-toggleToolByKey) | function | ×1 | ×1 | Show the tool, also in a shut or covered sidebar, or close it when it is on screen. Closing it puts the sidebar back as… | `src/frontend/components/ui/snap-view/sidebarTools.ts:83-96` |
| [`useIsInSidebar`](#interface-useIsInSidebar) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:22-24` |
| [`firstToolRect`](#interface-firstToolRect) | function | ×0 | ×0 | Where the tool's window lies before the user placed it, undefined for a kind that is no tool. | `src/frontend/components/ui/snap-view/sidebarTools.ts:40-45` |
| [`lastToolPath`](#interface-lastToolPath) | function | ×0 | ×0 | Where the tool was left, "" at first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:35-37` |

<a id="interface-useIsToolShown"></a>

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:27-32` · function · ×5 files · ×5 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front.

<a id="interface-isSidebarTool"></a>

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:18-20` · function · ×2 files · ×2 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

<a id="interface-openSidebarTool"></a>

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:72-80` · function · ×2 files · ×2 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string)
```

Show the tool at `path`: in its window when it has one, else in the sidebar, which it opens.

<a id="interface-dockInSidebar"></a>

**`dockInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:54-59` · function · ×1 files · ×1 uses

```ts
export function dockInSidebar(id: string)
```

Show the open view in the left sidebar. A tool there closes, any other view floats again.

<a id="interface-toggleSidebarTool"></a>

**`toggleSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:62-69` · function · ×1 files · ×1 uses

```ts
export function toggleSidebarTool(tool: SnapViewKind)
```

Open the tool in the sidebar, or close it wherever it is open.

<a id="interface-toggleToolByKey"></a>

**`toggleToolByKey`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:83-96` · function · ×1 files · ×1 uses

```ts
export function toggleToolByKey(tool: SnapViewKind)
```

Show the tool, also in a shut or covered sidebar, or close it when it is on screen. Closing it puts the sidebar back as it was.

<a id="interface-useIsInSidebar"></a>

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:22-24` · function · ×1 files · ×1 uses

```ts
export function useIsInSidebar(id: string): boolean
```

<a id="interface-firstToolRect"></a>

**`firstToolRect`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:40-45` · function · ×0 files · ×0 uses

```ts
export function firstToolRect({ sidebarTool }: SnapViewKind): SnapRect | undefined
```

Where the tool's window lies before the user placed it, undefined for a kind that is no tool.

<a id="interface-lastToolPath"></a>

**`lastToolPath`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:35-37` · function · ×0 files · ×0 uses

```ts
export function lastToolPath({ kind }: SnapViewKind): string
```

Where the tool was left, "" at first.
