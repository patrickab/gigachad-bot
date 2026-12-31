# `src/frontend/lib/settings/deviceSettings.ts`

Registry of the settings that belong to one browser, such as panel widths and open folders, kept in localStorage.

Listing per-device keys in one place shows what the browser stores and keeps readers in sync. Settings that follow the user to every device are stored on the server instead and have their own registry beside this one.

Consumes:
- The stored-string hook, which keeps readers in this tab and other tabs in sync
- The zoom key name owned by the desktop platform

Provides:
- Typed settings with a fallback whenever the stored value is missing or unreadable
- A direct read for event handlers, which must not act on a stale rendered value

Invariants:
- Keys whose reader parses the value itself are listed here too, but the list is not complete: archived directories, active worktrees and archived factory tasks keep their localStorage keys in their features
- A setting object passed to the hook keeps its identity across renders, or the setter changes on every render

State:
- localStorage, one key per setting; the wiki has one key per docs folder

Facts:
- Key names mix dashes, underscores and a `gigachad:` prefix; renaming one loses the user's stored value
- Flags also accept "1" as true, because the phone offer stored its dismissal that way
- The file panel is stored as a share between 0 and 1, not in pixels, so it fits any window

## Directory

- [`src/frontend/lib/settings/`](../settings.md)

## Imports

- [`src/frontend/hooks/useStoredString.ts`](../../hooks/useStoredString.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](../platform/desktop.ts.md)
- [`src/frontend/lib/storage.ts`](../storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/components/diagram/DiagramCard.tsx`](../../components/diagram/DiagramCard.tsx.md)
- [`src/frontend/components/diagram/DiagramSurface.tsx`](../../components/diagram/DiagramSurface.tsx.md)
- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](../../components/ui/snap-view/magnet.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/useShowsSessions.ts`](../../contexts/useShowsSessions.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](../../features/editor/canvas/CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](../../features/editor/canvas/CanvasToolbar.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/useCanvasScreenshot.ts`](../../features/editor/canvas/attachments/useCanvasScreenshot.ts.md)
- [`src/frontend/features/editor/canvas/exportCanvasPdf.ts`](../../features/editor/canvas/exportCanvasPdf.ts.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../features/factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](../../features/mobile/PhoneOffer.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/workbench/JoinedHalves.tsx`](../../features/workbench/JoinedHalves.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../features/workbench/WorkbenchSplit.tsx.md)
- [`src/frontend/lib/canvasRender.ts`](../canvasRender.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEVICE_SETTINGS`](#interface-DEVICE_SETTINGS) | constant | ×29 | ×43 |  | `src/frontend/lib/settings/deviceSettings.ts:61-110` |
| [`useDeviceSetting`](#interface-useDeviceSetting) | function | ×18 | ×23 | The value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:127-131` |
| [`readDeviceSetting`](#interface-readDeviceSetting) | function | ×7 | ×8 | The value now, for event handlers whose rendered value may be stale. | `src/frontend/lib/settings/deviceSettings.ts:118-120` |
| [`writeDeviceSetting`](#interface-writeDeviceSetting) | function | ×2 | ×2 |  | `src/frontend/lib/settings/deviceSettings.ts:122-124` |
| [`DeviceSetting`](#interface-DeviceSetting) | interface | ×0 | ×0 | A setting stored as a string under `key`; `fallback` applies while it is unset or unreadable. | `src/frontend/lib/settings/deviceSettings.ts:10-16` |

<a id="interface-DEVICE_SETTINGS"></a>

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:61-110` · constant · ×29 files · ×43 uses

```ts
export const DEVICE_SETTINGS
```

<a id="interface-useDeviceSetting"></a>

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:127-131` · function · ×18 files · ×23 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

The value and its setter, in sync across components and tabs.

<a id="interface-readDeviceSetting"></a>

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:118-120` · function · ×7 files · ×8 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

The value now, for event handlers whose rendered value may be stale.

<a id="interface-writeDeviceSetting"></a>

**`writeDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:122-124` · function · ×2 files · ×2 uses

```ts
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T)
```

<a id="interface-DeviceSetting"></a>

**`DeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:10-16` · interface · ×0 files · ×0 uses

```ts
export interface DeviceSetting<T>
```

A setting stored as a string under `key`; `fallback` applies while it is unset or unreadable.
