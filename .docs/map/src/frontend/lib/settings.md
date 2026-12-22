# `src/frontend/lib/settings`

?

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`deviceSettings.ts`](settings/deviceSettings.ts.md) | Per-device settings: the one registry of settings that belong to this browser (layout, open folders), kept in… |
| [`userSettings.ts`](settings/userSettings.ts.md)     | The registry of per-user settings synced to the server, with their frontend defaults and legacy local-storage migration. |

## Imports from

- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](client.md)
- [`src/frontend/lib/platform/`](platform.md)

## Imported by

- [`src/frontend/`](../../frontend.md)
- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/learn/`](../features/learn.md)
- [`src/frontend/features/mobile/`](../features/mobile.md)
- [`src/frontend/features/mobile/chat/`](../features/mobile/chat.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEVICE_SETTINGS`](settings/deviceSettings.ts.md#interface-DEVICE_SETTINGS) | constant | ×14 | ×21 |  | `src/frontend/lib/settings/deviceSettings.ts:64-97` |
| [`useUserSetting`](settings/userSettings.ts.md#interface-useUserSetting) | function | ×10 | ×14 | One setting's value for the user and its setter; re-renders when it changes. | `src/frontend/lib/settings/userSettings.ts:161-164` |
| [`useDeviceSetting`](settings/deviceSettings.ts.md#interface-useDeviceSetting) | function | ×8 | ×10 | One device setting's value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:110-114` |
| [`setUserSetting`](settings/userSettings.ts.md#interface-setUserSetting) | function | ×4 | ×4 | Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value. | `src/frontend/lib/settings/userSettings.ts:133-140` |
| [`rememberLastModel`](settings/userSettings.ts.md#interface-rememberLastModel) | function | ×3 | ×3 | Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing. | `src/frontend/lib/settings/userSettings.ts:143-145` |
| [`readDeviceSetting`](settings/deviceSettings.ts.md#interface-readDeviceSetting) | function | ×2 | ×2 | One device setting's value now, for event handlers that must not act on a rendered value that went stale. | `src/frontend/lib/settings/deviceSettings.ts:105-107` |
| [`useUserSettingsReady`](settings/userSettings.ts.md#interface-useUserSettingsReady) | function | ×2 | ×2 | A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers. | `src/frontend/lib/settings/userSettings.ts:167-169` |
| [`UserSettings`](settings/userSettings.ts.md#interface-UserSettings) | interface | ×1 | ×1 | Every per-user setting with the value it has for the user. | `src/frontend/lib/settings/userSettings.ts:15-32` |
| [`loadUserSettings`](settings/userSettings.ts.md#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions… | `src/frontend/lib/settings/userSettings.ts:112-130` |

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:64-97` · constant · ×14 files · ×21 uses

```ts
export const DEVICE_SETTINGS
```

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:161-164` · function · ×10 files · ×14 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

One setting's value for the user and its setter; re-renders when it changes.

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:110-114` · function · ×8 files · ×10 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

One device setting's value and its setter, in sync across components and tabs.

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:133-140` · function · ×4 files · ×4 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value.

**`rememberLastModel`** · `src/frontend/lib/settings/userSettings.ts:143-145` · function · ×3 files · ×3 uses

```ts
export function rememberLastModel(model: string)
```

Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing.

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:105-107` · function · ×2 files · ×2 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

One device setting's value now, for event handlers that must not act on a rendered value that went stale.

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:167-169` · function · ×2 files · ×2 uses

```ts
export function useUserSettingsReady(): boolean
```

A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers.

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:15-32` · interface · ×1 files · ×1 uses

```ts
export interface UserSettings
```

Every per-user setting with the value it has for the user.

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:112-130` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions in this browser.
