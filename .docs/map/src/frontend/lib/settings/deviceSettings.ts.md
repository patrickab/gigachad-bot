# `src/frontend/lib/settings/deviceSettings.ts`

Registry of the settings that belong to one browser, such as panel widths and open folders, kept in localStorage.

Listing per-device keys in one place shows what the browser stores and keeps readers in sync. Settings that follow the user to every device are stored on the server instead and have their own registry beside this one.

Consumes:
- The stored-string hook, which keeps readers in this tab and other tabs in sync
- Zoom and server-origin key names owned by the desktop platform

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
- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/components/ui/snap-view/magnet.ts`](../../components/ui/snap-view/magnet.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../features/factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](../../features/mobile/PhoneOffer.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEVICE_SETTINGS`](#interface-DEVICE_SETTINGS) | constant | ×18 | ×29 |  | `src/frontend/lib/settings/deviceSettings.ts:64-99` |
| [`useDeviceSetting`](#interface-useDeviceSetting) | function | ×12 | ×15 | One device setting's value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:117-121` |
| [`readDeviceSetting`](#interface-readDeviceSetting) | function | ×4 | ×5 | One device setting's value now, for event handlers that must not act on a rendered value that went stale. | `src/frontend/lib/settings/deviceSettings.ts:107-109` |
| [`writeDeviceSetting`](#interface-writeDeviceSetting) | function | ×1 | ×2 | Set one device setting from outside a component. | `src/frontend/lib/settings/deviceSettings.ts:112-114` |
| [`DeviceSetting`](#interface-DeviceSetting) | interface | ×0 | ×0 | A setting read through `useDeviceSetting`: stored as a string under `key`, `fallback` while unset or unreadable. | `src/frontend/lib/settings/deviceSettings.ts:13-19` |

<a id="interface-DEVICE_SETTINGS"></a>

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:64-99` · constant · ×18 files · ×29 uses

```ts
export const DEVICE_SETTINGS
```

<a id="interface-useDeviceSetting"></a>

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:117-121` · function · ×12 files · ×15 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

One device setting's value and its setter, in sync across components and tabs.

<a id="interface-readDeviceSetting"></a>

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:107-109` · function · ×4 files · ×5 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

One device setting's value now, for event handlers that must not act on a rendered value that went stale.

<a id="interface-writeDeviceSetting"></a>

**`writeDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:112-114` · function · ×1 files · ×2 uses

```ts
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T)
```

Set one device setting from outside a component.

<a id="interface-DeviceSetting"></a>

**`DeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:13-19` · interface · ×0 files · ×0 uses

```ts
export interface DeviceSetting<T>
```

A setting read through `useDeviceSetting`: stored as a string under `key`, `fallback` while unset or unreadable.
