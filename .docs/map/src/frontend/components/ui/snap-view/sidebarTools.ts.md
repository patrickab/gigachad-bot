# `src/frontend/components/ui/snap-view/sidebarTools.ts`

Runs the modes: left sidebar tools such as the factory, entered and left per tab with everything opened from them.

A mode is a sidebar tool docked in the left sidebar together with the pages opened from it. Buttons, keyboard shortcuts and views call here to enter, leave or show one, and the sidebar follows the tab in front.

Consumes:
- The view kinds with a sidebar tool, the open views registry and the sidebar takeover
- The front tab and the right panel

Provides:
- Toggling, entering and leaving a mode, showing a tool at a path, docking a view in the sidebar and whether a tool can be seen
- Leaving a mode closes its pages in the front tab, restores the sidebar's earlier collapsed or taken-over state and collapses the right panel unless the tab steps out instead

State:
- The mode of each tab (tool, path, repository, sidebar state before) in `sessionStorage`
- Each tool's last path and the last repository in module variables that a reload forgets

Facts:
- A tool floating as a window is no mode: toggling it closes it
- Entering a mode opens nothing in the middle; it closes a stage view of the front tab that was not opened from that mode
- A docked tool closes when another view takes the sidebar; any other view is covered and floats again for another view

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/SidebarTakeover.tsx`](../SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/center.ts`](../center.ts.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/projectThread.ts`](../../../features/pi/projectThread.ts.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../../features/pi/session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/useOverviewOnEntry.ts`](../../../features/pi/session-page/useOverviewOnEntry.ts.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsToolShown`](#interface-useIsToolShown) | function | ×5 | ×5 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:101-106` |
| [`toggleMode`](#interface-toggleMode) | function | ×4 | ×4 | Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. A tool in a window closes. | `src/frontend/components/ui/snap-view/sidebarTools.ts:224-230` |
| [`isSidebarTool`](#interface-isSidebarTool) | function | ×3 | ×3 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:92-94` |
| [`openSidebarTool`](#interface-openSidebarTool) | function | ×3 | ×3 | Show the tool at `path`: in its window when it has one, else as the mode of the tab in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:238-243` |
| [`enterMode`](#interface-enterMode) | function | ×2 | ×2 | Open the tool in the sidebar as the mode of the tab in front, in place of the mode before. | `src/frontend/components/ui/snap-view/sidebarTools.ts:152-167` |
| [`leaveMode`](#interface-leaveMode) | function | ×2 | ×2 | Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:192-201` |
| [`returnToDefaultView`](#interface-returnToDefaultView) | function | ×2 | ×2 | After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the… | `src/frontend/components/ui/snap-view/sidebarTools.ts:218-221` |
| [`stepOutOfMode`](#interface-stepOutOfMode) | function | ×2 | ×2 | Close the innermost thing over the tab's chat: what covers it, the pages of its mode, then the mode. Tells whether… | `src/frontend/components/ui/snap-view/sidebarTools.ts:213-215` |
| [`useModeRepo`](#interface-useModeRepo) | function | ×2 | ×2 | The checkout the mode `kind` was opened for in the tab in front, null when it follows the session. | `src/frontend/components/ui/snap-view/sidebarTools.ts:82-85` |
| [`useShownModeKind`](#interface-useShownModeKind) | function | ×2 | ×2 | The mode in the sidebar, null without one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:88-90` |
| [`closePagesOverCompanion`](#interface-closePagesOverCompanion) | function | ×1 | ×1 | Close what was opened from the mode over its companion. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:179-189` |
| [`dockInSidebar`](#interface-dockInSidebar) | function | ×1 | ×1 | Show the open view in the left sidebar. A tool there closes; any other view is covered by a tool and floats again for… | `src/frontend/components/ui/snap-view/sidebarTools.ts:131-136` |
| [`isModeOpen`](#interface-isModeOpen) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:176` |
| [`lastModeRepo`](#interface-lastModeRepo) | constant | ×1 | ×1 | The checkout a mode was last opened for, null before the first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:79` |
| [`modeRepo`](#interface-modeRepo) | function | ×1 | ×1 | `useModeRepo` outside of rendering. | `src/frontend/components/ui/snap-view/sidebarTools.ts:73-76` |
| [`showCompanion`](#interface-showCompanion) | function | ×1 | ×1 | Show the mode's companion beside the tab in front, which has one of its own. | `src/frontend/components/ui/snap-view/sidebarTools.ts:170-174` |
| [`uncoverTab`](#interface-uncoverTab) | constant | ×1 | ×1 | Close what covers the whole tab in front. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:210` |
| [`useIsInSidebar`](#interface-useIsInSidebar) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:96-98` |
| [`firstToolRect`](#interface-firstToolRect) | function | ×0 | ×0 | Where the tool's window lies before the user placed it, undefined for a kind that is no tool. | `src/frontend/components/ui/snap-view/sidebarTools.ts:114-119` |
| [`lastToolPath`](#interface-lastToolPath) | function | ×0 | ×0 | Where the tool was left, "" at first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:109-111` |

<a id="interface-useIsToolShown"></a>

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:101-106` · function · ×5 files · ×5 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front.

<a id="interface-toggleMode"></a>

**`toggleMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:224-230` · function · ×4 files · ×4 uses

```ts
export function toggleMode(tool: SnapViewKind, { repo = null, isOfRepo = false }: { repo?: string | null; isOfRepo?: boolean } = {})
```

Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. A tool in a window closes.

<a id="interface-isSidebarTool"></a>

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:92-94` · function · ×3 files · ×3 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

<a id="interface-openSidebarTool"></a>

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:238-243` · function · ×3 files · ×3 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string)
```

Show the tool at `path`: in its window when it has one, else as the mode of the tab in front.

<a id="interface-enterMode"></a>

**`enterMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:152-167` · function · ×2 files · ×2 uses

```ts
export function enterMode(tool: SnapViewKind, { path = lastToolPath(tool), repo = null, withCompanion = false }: Entering = {})
```

Open the tool in the sidebar as the mode of the tab in front, in place of the mode before.

<a id="interface-leaveMode"></a>

**`leaveMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:192-201` · function · ×2 files · ×2 uses

```ts
export function leaveMode(): boolean
```

Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one.

<a id="interface-returnToDefaultView"></a>

**`returnToDefaultView`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:218-221` · function · ×2 files · ×2 uses

```ts
export function returnToDefaultView()
```

After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the sidebar nothing happens.

<a id="interface-stepOutOfMode"></a>

**`stepOutOfMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:213-215` · function · ×2 files · ×2 uses

```ts
export function stepOutOfMode(): boolean
```

Close the innermost thing over the tab's chat: what covers it, the pages of its mode, then the mode. Tells whether there was one.

<a id="interface-useModeRepo"></a>

**`useModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:82-85` · function · ×2 files · ×2 uses

```ts
export function useModeRepo(kind: string): string | null
```

The checkout the mode `kind` was opened for in the tab in front, null when it follows the session.

<a id="interface-useShownModeKind"></a>

**`useShownModeKind`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:88-90` · function · ×2 files · ×2 uses

```ts
export function useShownModeKind(): string | null
```

The mode in the sidebar, null without one.

<a id="interface-closePagesOverCompanion"></a>

**`closePagesOverCompanion`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:179-189` · function · ×1 files · ×1 uses

```ts
export function closePagesOverCompanion(): boolean
```

Close what was opened from the mode over its companion. Tells whether there was anything.

<a id="interface-dockInSidebar"></a>

**`dockInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:131-136` · function · ×1 files · ×1 uses

```ts
export function dockInSidebar(id: string)
```

Show the open view in the left sidebar. A tool there closes; any other view is covered by a tool and floats again for another view.

<a id="interface-isModeOpen"></a>

**`isModeOpen`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:176` · constant · ×1 files · ×1 uses

```ts
export const isModeOpen
```

<a id="interface-lastModeRepo"></a>

**`lastModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:79` · constant · ×1 files · ×1 uses

```ts
export const lastModeRepo
```

The checkout a mode was last opened for, null before the first.

<a id="interface-modeRepo"></a>

**`modeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:73-76` · function · ×1 files · ×1 uses

```ts
export function modeRepo(kind: string): string | null
```

`useModeRepo` outside of rendering.

<a id="interface-showCompanion"></a>

**`showCompanion`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:170-174` · function · ×1 files · ×1 uses

```ts
export function showCompanion(tool: SnapViewKind)
```

Show the mode's companion beside the tab in front, which has one of its own.

<a id="interface-uncoverTab"></a>

**`uncoverTab`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:210` · constant · ×1 files · ×1 uses

```ts
export const uncoverTab
```

Close what covers the whole tab in front. Tells whether there was anything.

<a id="interface-useIsInSidebar"></a>

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:96-98` · function · ×1 files · ×1 uses

```ts
export function useIsInSidebar(id: string): boolean
```

<a id="interface-firstToolRect"></a>

**`firstToolRect`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:114-119` · function · ×0 files · ×0 uses

```ts
export function firstToolRect({ sidebarTool }: SnapViewKind): SnapRect | undefined
```

Where the tool's window lies before the user placed it, undefined for a kind that is no tool.

<a id="interface-lastToolPath"></a>

**`lastToolPath`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:109-111` · function · ×0 files · ×0 uses

```ts
export function lastToolPath({ kind }: SnapViewKind): string
```

Where the tool was left, "" at first.
