# `src/frontend/components/ui/snap-view/sidebarTools.ts`

Runs the modes: left sidebar tools such as the factory, entered and left per tab with everything opened from them.

A mode is a sidebar tool docked in the left sidebar together with the pages opened from it. Buttons, keyboard shortcuts and views call here to enter, leave or show one, and the sidebar follows the tab in front.

Consumes:
- The view kinds with a sidebar tool, the open views registry and the sidebar takeover
- The front tab and the right panel
- The per-window session state storage and the device's sidebar-collapsed setting
- A view kind's `save`, before closing a view that lost its sidebar place

Provides:
- Toggling, entering and leaving a mode, showing a tool at a path, docking a view in the sidebar and whether a tool can be seen
- Leaving a mode closes its pages in the front tab, restores the sidebar's earlier collapsed or taken-over state and collapses the right panel unless the tab steps out instead
- Stepping out closes the innermost thing over the tab's chat first, the mode last

State:
- The mode of each tab (tool, path, repository, sidebar state before) in session state under `gigachad:modes`, which outlasts a restart of the desktop app
- Each tool's last path and the last repository in module variables that a reload forgets

Facts:
- At most 100 modes are kept, the least recently set dropped first: closed tabs leave theirs behind and the storage can be lasting
- A tool floating as a window is no mode: toggling it enters the mode, which docks it in the sidebar, unless no repository is given and the tool has nothing for the session in front
- Entering a mode opens nothing in the middle; it closes a stage view of the front tab that was not opened from that mode
- A docked tool closes when another view takes the sidebar; any other view there is covered by a tool and returns later
- A view with a ledge displaced by a view that is no tool waits unseen for its save, then closes, or floats as a window when the save is refused; one brought back meanwhile stays
- Any other view displaced by a view that is no tool floats again

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)

## Imports

- [`src/frontend/components/ui/SidebarTakeover.tsx`](../SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/center.ts`](../center.ts.md)
- [`src/frontend/components/ui/snap-view/content.ts`](content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](openViews.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/store.ts`](../../../lib/store.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppShell.tsx`](../../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/app/_components/CanvasLedge.tsx`](../../../app/_components/CanvasLedge.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](SidebarView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/SidebarToggleButton.tsx`](../../../features/navigation/SidebarToggleButton.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](../../../features/navigation/useCodeMounts.ts.md)
- [`src/frontend/features/pi/PiComposer.tsx`](../../../features/pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../../../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../../features/zettelkasten/snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useIsToolShown`](#interface-useIsToolShown) | function | ×6 | ×6 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:96-101` |
| [`toggleMode`](#interface-toggleMode) | function | ×4 | ×5 | Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. Without a `repo` it opens… | `src/frontend/components/ui/snap-view/sidebarTools.ts:245-251` |
| [`useShownModeKind`](#interface-useShownModeKind) | function | ×3 | ×3 | The mode in the sidebar, null without one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:83-85` |
| [`enterMode`](#interface-enterMode) | function | ×2 | ×2 | Open the tool in the sidebar as the mode of the tab in front, in place of the mode before. | `src/frontend/components/ui/snap-view/sidebarTools.ts:163-178` |
| [`isSidebarTool`](#interface-isSidebarTool) | function | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` |
| [`leaveMode`](#interface-leaveMode) | function | ×2 | ×4 | Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:203-212` |
| [`returnToDefaultView`](#interface-returnToDefaultView) | function | ×2 | ×2 | After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the… | `src/frontend/components/ui/snap-view/sidebarTools.ts:239-242` |
| [`showInSidebar`](#interface-showInSidebar) | function | ×2 | ×3 | `dockInSidebar`, with the sidebar open and nothing over it. | `src/frontend/components/ui/snap-view/sidebarTools.ts:143-147` |
| [`stepOutOfMode`](#interface-stepOutOfMode) | function | ×2 | ×2 | Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then… | `src/frontend/components/ui/snap-view/sidebarTools.ts:234-236` |
| [`closePagesOverCompanion`](#interface-closePagesOverCompanion) | function | ×1 | ×1 | Close what was opened from the mode over its companion. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:190-200` |
| [`isModeOpen`](#interface-isModeOpen) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:187` |
| [`lastModeRepo`](#interface-lastModeRepo) | constant | ×1 | ×1 | The checkout a mode was last opened for, null before the first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:75` |
| [`modeRepo`](#interface-modeRepo) | constant | ×1 | ×2 | `useModeRepo` outside of rendering. | `src/frontend/components/ui/snap-view/sidebarTools.ts:72` |
| [`openSidebarTool`](#interface-openSidebarTool) | function | ×1 | ×1 | Show the tool at `path` as the mode of the tab in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:259-262` |
| [`uncoverTab`](#interface-uncoverTab) | constant | ×1 | ×1 | Close what covers the whole tab in front. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:231` |
| [`useModeRepo`](#interface-useModeRepo) | function | ×1 | ×1 | The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:78-80` |
| [`dockInSidebar`](#interface-dockInSidebar) | function | ×0 | ×0 | Show the open view in the left sidebar. A tool there closes; any other view is covered by a tool, and for another view… | `src/frontend/components/ui/snap-view/sidebarTools.ts:128-140` |
| [`lastToolPath`](#interface-lastToolPath) | function | ×0 | ×0 | Where the tool was left, "" at first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:104-106` |
| [`useIsInSidebar`](#interface-useIsInSidebar) | function | ×0 | ×0 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:91-93` |

<a id="interface-useIsToolShown"></a>

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:96-101` · function · ×6 files · ×6 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front.

<a id="interface-toggleMode"></a>

**`toggleMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:245-251` · function · ×4 files · ×5 uses

```ts
export function toggleMode(tool: SnapViewKind, { repo = null, isOfRepo = false }: { repo?: string | null; isOfRepo?: boolean } = {})
```

Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. Without a `repo` it opens only when it has something for the session in front.

<a id="interface-useShownModeKind"></a>

**`useShownModeKind`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:83-85` · function · ×3 files · ×3 uses

```ts
export function useShownModeKind(): string | null
```

The mode in the sidebar, null without one.

<a id="interface-enterMode"></a>

**`enterMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:163-178` · function · ×2 files · ×2 uses

```ts
export function enterMode(tool: SnapViewKind, { path = lastToolPath(tool), repo = null, withCompanion = false }: Entering = {})
```

Open the tool in the sidebar as the mode of the tab in front, in place of the mode before.

<a id="interface-isSidebarTool"></a>

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` · function · ×2 files · ×2 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

<a id="interface-leaveMode"></a>

**`leaveMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:203-212` · function · ×2 files · ×4 uses

```ts
export function leaveMode(): boolean
```

Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one.

<a id="interface-returnToDefaultView"></a>

**`returnToDefaultView`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:239-242` · function · ×2 files · ×2 uses

```ts
export function returnToDefaultView()
```

After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the sidebar nothing happens.

<a id="interface-showInSidebar"></a>

**`showInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:143-147` · function · ×2 files · ×3 uses

```ts
export function showInSidebar(id: string)
```

`dockInSidebar`, with the sidebar open and nothing over it.

<a id="interface-stepOutOfMode"></a>

**`stepOutOfMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:234-236` · function · ×2 files · ×2 uses

```ts
export function stepOutOfMode(): boolean
```

Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then the mode. Tells whether there was one.

<a id="interface-closePagesOverCompanion"></a>

**`closePagesOverCompanion`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:190-200` · function · ×1 files · ×1 uses

```ts
export function closePagesOverCompanion(): boolean
```

Close what was opened from the mode over its companion. Tells whether there was anything.

<a id="interface-isModeOpen"></a>

**`isModeOpen`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:187` · constant · ×1 files · ×1 uses

```ts
export const isModeOpen
```

<a id="interface-lastModeRepo"></a>

**`lastModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:75` · constant · ×1 files · ×1 uses

```ts
export const lastModeRepo
```

The checkout a mode was last opened for, null before the first.

<a id="interface-modeRepo"></a>

**`modeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:72` · constant · ×1 files · ×2 uses

```ts
export const modeRepo
```

`useModeRepo` outside of rendering.

<a id="interface-openSidebarTool"></a>

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:259-262` · function · ×1 files · ×1 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string)
```

Show the tool at `path` as the mode of the tab in front.

<a id="interface-uncoverTab"></a>

**`uncoverTab`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:231` · constant · ×1 files · ×1 uses

```ts
export const uncoverTab
```

Close what covers the whole tab in front. Tells whether there was anything.

<a id="interface-useModeRepo"></a>

**`useModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:78-80` · function · ×1 files · ×1 uses

```ts
export function useModeRepo(kind: string): string | null
```

The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front.

<a id="interface-dockInSidebar"></a>

**`dockInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:128-140` · function · ×0 files · ×0 uses

```ts
export function dockInSidebar(id: string)
```

Show the open view in the left sidebar. A tool there closes; any other view is covered by a tool, and for another view it floats again, or closes once saved when its kind has a ledge.

<a id="interface-lastToolPath"></a>

**`lastToolPath`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:104-106` · function · ×0 files · ×0 uses

```ts
export function lastToolPath({ kind }: SnapViewKind): string
```

Where the tool was left, "" at first.

<a id="interface-useIsInSidebar"></a>

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:91-93` · function · ×0 files · ×0 uses

```ts
export function useIsInSidebar(id: string): boolean
```
