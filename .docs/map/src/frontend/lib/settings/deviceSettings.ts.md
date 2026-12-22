# `src/frontend/lib/settings/deviceSettings.ts`

Per-device settings: the one registry of settings that belong to this browser (layout, open folders), kept in…

## Directory

- [`src/frontend/lib/settings/`](../settings.md)

## Imports

- [`src/frontend/hooks/useStoredString.ts`](../../hooks/useStoredString.ts.md)
- [`src/frontend/lib/platform/desktop.ts`](../platform/desktop.ts.md)
- [`src/frontend/lib/storage.ts`](../storage.ts.md)

## Imported by

- [`src/frontend/components/ui/columnResize.tsx`](../../components/ui/columnResize.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../../features/editor/FilePanel.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/factory/FactoryBoard.tsx`](../../features/factory/FactoryBoard.tsx.md)
- [`src/frontend/features/learn/LearnSidebar.tsx`](../../features/learn/LearnSidebar.tsx.md)
- [`src/frontend/features/mobile/PhoneOffer.tsx`](../../features/mobile/PhoneOffer.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/agentsTable.ts`](../../features/pi/agentsTable.ts.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](../../features/workbench/WorkbenchSplit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEVICE_SETTINGS`](#interface-DEVICE_SETTINGS) | constant | ×14 | ×21 |  | `src/frontend/lib/settings/deviceSettings.ts:64-97` |
| [`useDeviceSetting`](#interface-useDeviceSetting) | function | ×8 | ×10 | One device setting's value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:110-114` |
| [`readDeviceSetting`](#interface-readDeviceSetting) | function | ×2 | ×2 | One device setting's value now, for event handlers that must not act on a rendered value that went stale. | `src/frontend/lib/settings/deviceSettings.ts:105-107` |
| [`DeviceSetting`](#interface-DeviceSetting) | interface | ×0 | ×0 | A setting read through `useDeviceSetting`: stored as a string under `key`, `fallback` while unset or unreadable. | `src/frontend/lib/settings/deviceSettings.ts:13-19` |

<a id="interface-DEVICE_SETTINGS"></a>

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:64-97` · constant · ×14 files · ×21 uses

```ts
export const DEVICE_SETTINGS
```

<a id="interface-useDeviceSetting"></a>

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:110-114` · function · ×8 files · ×10 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

One device setting's value and its setter, in sync across components and tabs.

<a id="interface-readDeviceSetting"></a>

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:105-107` · function · ×2 files · ×2 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

One device setting's value now, for event handlers that must not act on a rendered value that went stale.

<a id="interface-DeviceSetting"></a>

**`DeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:13-19` · interface · ×0 files · ×0 uses

```ts
export interface DeviceSetting<T>
```

A setting read through `useDeviceSetting`: stored as a string under `key`, `fallback` while unset or unreadable.
