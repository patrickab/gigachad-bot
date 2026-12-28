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
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DEVICE_SETTINGS`](settings/deviceSettings.ts.md#interface-DEVICE_SETTINGS) | constant | ×18 | ×29 |  | `src/frontend/lib/settings/deviceSettings.ts:64-99` |
| [`useDeviceSetting`](settings/deviceSettings.ts.md#interface-useDeviceSetting) | function | ×12 | ×15 | One device setting's value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:117-121` |
| [`useUserSetting`](settings/userSettings.ts.md#interface-useUserSetting) | function | ×12 | ×18 | One setting's value for the user and its setter; re-renders when it changes. | `src/frontend/lib/settings/userSettings.ts:222-225` |
| [`setUserSetting`](settings/userSettings.ts.md#interface-setUserSetting) | function | ×5 | ×5 | Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value. | `src/frontend/lib/settings/userSettings.ts:165-178` |
| [`readDeviceSetting`](settings/deviceSettings.ts.md#interface-readDeviceSetting) | function | ×4 | ×5 | One device setting's value now, for event handlers that must not act on a rendered value that went stale. | `src/frontend/lib/settings/deviceSettings.ts:107-109` |
| [`rememberLastModel`](settings/userSettings.ts.md#interface-rememberLastModel) | function | ×4 | ×4 | Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing. | `src/frontend/lib/settings/userSettings.ts:181-183` |
| [`useUserSettingsReady`](settings/userSettings.ts.md#interface-useUserSettingsReady) | function | ×2 | ×2 | A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers. | `src/frontend/lib/settings/userSettings.ts:228-230` |
| [`UserSettings`](settings/userSettings.ts.md#interface-UserSettings) | interface | ×1 | ×1 | Every per-user setting with the value it has for the user. | `src/frontend/lib/settings/userSettings.ts:18-36` |
| [`loadUserSettings`](settings/userSettings.ts.md#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions… | `src/frontend/lib/settings/userSettings.ts:133-155` |
| [`loadUserSettingsAtStart`](settings/userSettings.ts.md#interface-loadUserSettingsAtStart) | function | ×1 | ×1 | Loads the settings on the first call of an app start; a failed load leaves the cached ones. | `src/frontend/lib/settings/userSettings.ts:158-162` |
| [`writeDeviceSetting`](settings/deviceSettings.ts.md#interface-writeDeviceSetting) | function | ×1 | ×2 | Set one device setting from outside a component. | `src/frontend/lib/settings/deviceSettings.ts:112-114` |

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:64-99` · constant · ×18 files · ×29 uses

```ts
export const DEVICE_SETTINGS
```

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:117-121` · function · ×12 files · ×15 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

One device setting's value and its setter, in sync across components and tabs.

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:222-225` · function · ×12 files · ×18 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

One setting's value for the user and its setter; re-renders when it changes.

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:165-178` · function · ×5 files · ×5 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value.

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:107-109` · function · ×4 files · ×5 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

One device setting's value now, for event handlers that must not act on a rendered value that went stale.

**`rememberLastModel`** · `src/frontend/lib/settings/userSettings.ts:181-183` · function · ×4 files · ×4 uses

```ts
export function rememberLastModel(model: string)
```

Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing.

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:228-230` · function · ×2 files · ×2 uses

```ts
export function useUserSettingsReady(): boolean
```

A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers.

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:18-36` · interface · ×1 files · ×1 uses

```ts
export interface UserSettings
```

Every per-user setting with the value it has for the user.

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:133-155` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions in this browser.

**`loadUserSettingsAtStart`** · `src/frontend/lib/settings/userSettings.ts:158-162` · function · ×1 files · ×1 uses

```ts
export function loadUserSettingsAtStart()
```

Loads the settings on the first call of an app start; a failed load leaves the cached ones.

**`writeDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:112-114` · function · ×1 files · ×2 uses

```ts
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T)
```

Set one device setting from outside a component.
