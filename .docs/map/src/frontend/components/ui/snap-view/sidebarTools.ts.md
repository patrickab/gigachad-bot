# `src/frontend/components/ui/snap-view/sidebarTools.ts`

The tools of the left sidebar: views with a button in its head (`sidebarTool` of their `defineSnapView`), e.g. memory…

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
| [`useIsToolShown`](#interface-useIsToolShown) | function | ×5 | ×5 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front, where it need not… | `src/frontend/components/ui/snap-view/sidebarTools.ts:33-38` |
| [`isSidebarTool`](#interface-isSidebarTool) | function | ×2 | ×2 | Whether the open view is one of the sidebar's tools. | `src/frontend/components/ui/snap-view/sidebarTools.ts:23-25` |
| [`openSidebarTool`](#interface-openSidebarTool) | function | ×2 | ×2 | Show the tool at `path`: where it is open already, else in the sidebar, which it opens. | `src/frontend/components/ui/snap-view/sidebarTools.ts:79-87` |
| [`dockInSidebar`](#interface-dockInSidebar) | function | ×1 | ×1 | Show the open view in the left sidebar, in place of what it shows. | `src/frontend/components/ui/snap-view/sidebarTools.ts:60-66` |
| [`toggleSidebarTool`](#interface-toggleSidebarTool) | function | ×1 | ×1 | Open the tool in the sidebar, or close it wherever it is open. | `src/frontend/components/ui/snap-view/sidebarTools.ts:69-76` |
| [`toggleToolByKey`](#interface-toggleToolByKey) | function | ×1 | ×1 | What a tool's shortcut does: shows the tool, also in a shut or covered sidebar, or closes it when it is on screen. | `src/frontend/components/ui/snap-view/sidebarTools.ts:90-103` |
| [`useIsInSidebar`](#interface-useIsInSidebar) | function | ×1 | ×1 | Whether the view `id` lies in the left sidebar, where it is slim. | `src/frontend/components/ui/snap-view/sidebarTools.ts:28-30` |
| [`firstToolRect`](#interface-firstToolRect) | function | ×0 | ×0 | The tool's window before the user placed it: at the right, away from the sidebar. | `src/frontend/components/ui/snap-view/sidebarTools.ts:46-51` |
| [`lastToolPath`](#interface-lastToolPath) | function | ×0 | ×0 | Where the tool was left, "" at first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:41-43` |

<a id="interface-useIsToolShown"></a>

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:33-38` · function · ×5 files · ×5 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front, where it need not refresh.

<a id="interface-isSidebarTool"></a>

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:23-25` · function · ×2 files · ×2 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

Whether the open view is one of the sidebar's tools.

<a id="interface-openSidebarTool"></a>

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:79-87` · function · ×2 files · ×2 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string)
```

Show the tool at `path`: where it is open already, else in the sidebar, which it opens.

<a id="interface-dockInSidebar"></a>

**`dockInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:60-66` · function · ×1 files · ×1 uses

```ts
export function dockInSidebar(id: string)
```

Show the open view in the left sidebar, in place of what it shows.

<a id="interface-toggleSidebarTool"></a>

**`toggleSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:69-76` · function · ×1 files · ×1 uses

```ts
export function toggleSidebarTool(tool: SnapViewKind)
```

Open the tool in the sidebar, or close it wherever it is open.

<a id="interface-toggleToolByKey"></a>

**`toggleToolByKey`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:90-103` · function · ×1 files · ×1 uses

```ts
export function toggleToolByKey(tool: SnapViewKind)
```

What a tool's shortcut does: shows the tool, also in a shut or covered sidebar, or closes it when it is on screen.

<a id="interface-useIsInSidebar"></a>

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function useIsInSidebar(id: string): boolean
```

Whether the view `id` lies in the left sidebar, where it is slim.

<a id="interface-firstToolRect"></a>

**`firstToolRect`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:46-51` · function · ×0 files · ×0 uses

```ts
export function firstToolRect({ sidebarTool }: SnapViewKind): SnapRect | undefined
```

The tool's window before the user placed it: at the right, away from the sidebar.

<a id="interface-lastToolPath"></a>

**`lastToolPath`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:41-43` · function · ×0 files · ×0 uses

```ts
export function lastToolPath({ kind }: SnapViewKind): string
```

Where the tool was left, "" at first.
