# `src/frontend/lib/settings`

Defines the app's settings and stores them: per user on the server, or per browser on the device.

Two registries list the settings, so it is clear what is stored where and the views of a page that read a setting through them show the same value. The user registry gives each setting its default; the device registry holds only the storage key of a setting whose reader parses the value itself, and that reader has the default. Settings that should follow the user to every device, such as theme and default model, go to the server; those that fit only one browser, such as panel widths, stay in its localStorage.

A changed user setting shows at once and is then saved; if saving fails, the server's value is loaded again and the change reverts without a message, unless that load fails too or both the change and its failure fell into a load already running. An open page takes over a user setting changed in another tab at once, and reads the server again when it becomes visible; neither replaces a value whose save is still unanswered. User settings are also cached in the browser, where the page's startup script reads theme, custom theme and glass look before the first paint. Device settings are kept in sync between components and between open tabs, except the desktop app's page zoom and the open groups of the factory's Plans tab, which are read once when the page or panel opens.

## Boundaries

- The defaults of user settings live here and not on the server, which stores and returns only what the user changed; the startup script (`src/frontend/lib/theme/startupTheme.ts`) assumes those of theme and glass look: dark, without glass
- A localStorage key that holds a device setting belongs here, also one whose reader parses the value itself; archived code directories, active worktrees and archived factory tasks are not listed and keep their keys in their features

## Where to change

- Add a setting that follows the user to every device, or change its default: `src/frontend/lib/settings/userSettings.ts`
- Remember a layout or view choice in this browser only: `src/frontend/lib/settings/deviceSettings.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`deviceSettings.ts`](settings/deviceSettings.ts.md) | Registry of the settings that belong to one browser, such as panel widths and open folders, kept in localStorage. |
| [`userSettings.ts`](settings/userSettings.ts.md)     | Registry of the settings that follow the user to every device, such as theme and default model, stored on the server. |

## Imports from

- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](client.md)
- [`src/frontend/lib/platform/`](platform.md)
- [`src/frontend/lib/theme/`](theme.md)

## Imported by

- [`src/frontend/`](../../frontend.md)
- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/mobile/`](../features/mobile.md)
- [`src/frontend/features/mobile/chat/`](../features/mobile/chat.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/findings/`](../features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEVICE_SETTINGS`](settings/deviceSettings.ts.md#interface-DEVICE_SETTINGS) | constant | ×20 | ×30 |  | `src/frontend/lib/settings/deviceSettings.ts:61-100` |
| [`useDeviceSetting`](settings/deviceSettings.ts.md#interface-useDeviceSetting) | function | ×11 | ×14 | The value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:117-121` |
| [`useUserSetting`](settings/userSettings.ts.md#interface-useUserSetting) | function | ×11 | ×17 |  | `src/frontend/lib/settings/userSettings.ts:208-211` |
| [`setUserSetting`](settings/userSettings.ts.md#interface-setUserSetting) | function | ×5 | ×5 | Changes one setting: shown at once and stored on the server, back to the server's value when storing fails. | `src/frontend/lib/settings/userSettings.ts:154-167` |
| [`rememberLastModel`](settings/userSettings.ts.md#interface-rememberLastModel) | function | ×4 | ×4 |  | `src/frontend/lib/settings/userSettings.ts:169-171` |
| [`readDeviceSetting`](settings/deviceSettings.ts.md#interface-readDeviceSetting) | function | ×3 | ×5 | The value now, for event handlers whose rendered value may be stale. | `src/frontend/lib/settings/deviceSettings.ts:108-110` |
| [`useUserSettingsReady`](settings/userSettings.ts.md#interface-useUserSettingsReady) | function | ×3 | ×3 | False only on a browser's first visit, until the server answers. | `src/frontend/lib/settings/userSettings.ts:214-216` |
| [`UserSettings`](settings/userSettings.ts.md#interface-UserSettings) | interface | ×1 | ×1 |  | `src/frontend/lib/settings/userSettings.ts:13-30` |
| [`loadUserSettings`](settings/userSettings.ts.md#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server; a change made meanwhile stays. | `src/frontend/lib/settings/userSettings.ts:122-144` |
| [`loadUserSettingsAtStart`](settings/userSettings.ts.md#interface-loadUserSettingsAtStart) | function | ×1 | ×1 | Loads the settings on the first call of an app start; a failed load leaves the cached ones. | `src/frontend/lib/settings/userSettings.ts:147-151` |
| [`writeDeviceSetting`](settings/deviceSettings.ts.md#interface-writeDeviceSetting) | function | ×1 | ×1 |  | `src/frontend/lib/settings/deviceSettings.ts:112-114` |

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:61-100` · constant · ×20 files · ×30 uses

```ts
export const DEVICE_SETTINGS
```

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:117-121` · function · ×11 files · ×14 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

The value and its setter, in sync across components and tabs.

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:208-211` · function · ×11 files · ×17 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:154-167` · function · ×5 files · ×5 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting: shown at once and stored on the server, back to the server's value when storing fails.

**`rememberLastModel`** · `src/frontend/lib/settings/userSettings.ts:169-171` · function · ×4 files · ×4 uses

```ts
export function rememberLastModel(model: string)
```

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:108-110` · function · ×3 files · ×5 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

The value now, for event handlers whose rendered value may be stale.

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:214-216` · function · ×3 files · ×3 uses

```ts
export function useUserSettingsReady(): boolean
```

False only on a browser's first visit, until the server answers.

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:13-30` · interface · ×1 files · ×1 uses

```ts
export interface UserSettings
```

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:122-144` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server; a change made meanwhile stays.

**`loadUserSettingsAtStart`** · `src/frontend/lib/settings/userSettings.ts:147-151` · function · ×1 files · ×1 uses

```ts
export function loadUserSettingsAtStart()
```

Loads the settings on the first call of an app start; a failed load leaves the cached ones.

**`writeDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:112-114` · function · ×1 files · ×1 uses

```ts
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T)
```
