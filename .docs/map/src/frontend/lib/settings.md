# `src/frontend/lib/settings`

Defines the app's settings and stores them: per user on the server, or per browser on the device.

Two registries list the settings, so it is clear what is stored where and the views of a page that read a setting through them show the same value. The user registry gives each setting its default; the device registry holds only the storage key of a setting whose reader parses the value itself, and that reader has the default. Settings that should follow the user to every device, such as theme, default model and what every chat sends along, go to the server; those that fit only one browser, such as panel widths, stay in its localStorage. A phone's choice of the phone UI is one of the latter: `phoneStart.ts` also makes the inline script that the root layout puts into the page, which opens the phone UI at the app's bare address once chosen.

A changed user setting shows at once and is then saved; if saving fails, the server's value is loaded again and the change reverts without a message, unless that load fails too or both the change and its failure fell into a load already running. An open page takes over a user setting changed in another tab at once, reads the settings again when the backend's change feed reports a changed setting, as after a change on another device or one taken over from another host, and reads them when it becomes visible; none of these replaces a value whose save is still unanswered. User settings are also cached in the browser, where the page's startup script reads theme, custom theme and glass look before the first paint. Device settings are kept in sync between components and between open tabs, except the desktop app's page zoom, which is read when the page opens.

## Boundaries

- The defaults of user settings live here and not on the server, which stores and returns only what the user changed; the startup script (`src/frontend/lib/theme/startupTheme.ts`) assumes those of theme and glass look: dark, without glass
- A localStorage key that holds a device setting belongs here, also one whose reader parses the value itself; archived code directories, active worktrees and archived factory tasks are not listed and keep their keys in their features

## Where to change

- Add a setting that follows the user to every device, or change its default: `src/frontend/lib/settings/userSettings.ts`
- Remember a layout or view choice in this browser only: `src/frontend/lib/settings/deviceSettings.ts`
- Change when a phone opens the phone UI by itself: `src/frontend/lib/settings/phoneStart.ts`

## Parent

- [`src/frontend/lib/`](../lib.md)

## Contents

| Name                                                 | Description |
| ---------------------------------------------------- | --- |
| [`deviceSettings.ts`](settings/deviceSettings.ts.md) | Registry of the settings that belong to one browser, such as panel widths and open folders, kept in localStorage. |
| [`phoneStart.ts`](settings/phoneStart.ts.md)         | A phone's choice of the phone UI: what counts as a phone, where the choice is stored, and the inline head script that… |
| [`userSettings.ts`](settings/userSettings.ts.md)     | Registry of the settings that follow the user to every device, such as theme and default model, stored on the server. |

## Imports from

- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](client.md)
- [`src/frontend/lib/platform/`](platform.md)
- [`src/frontend/lib/theme/`](theme.md)

## Imported by

- [`src/frontend/`](../../frontend.md)
- [`src/frontend/app/`](../app.md)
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
| [`DEVICE_SETTINGS`](settings/deviceSettings.ts.md#interface-DEVICE_SETTINGS) | constant | ×20 | ×32 |  | `src/frontend/lib/settings/deviceSettings.ts:62-102` |
| [`useUserSetting`](settings/userSettings.ts.md#interface-useUserSetting) | function | ×13 | ×25 |  | `src/frontend/lib/settings/userSettings.ts:227-230` |
| [`useDeviceSetting`](settings/deviceSettings.ts.md#interface-useDeviceSetting) | function | ×11 | ×16 | The value and its setter, in sync across components and tabs. | `src/frontend/lib/settings/deviceSettings.ts:119-123` |
| [`setUserSetting`](settings/userSettings.ts.md#interface-setUserSetting) | function | ×5 | ×5 | Changes one setting: shown at once and stored on the server, back to the server's value when storing fails. | `src/frontend/lib/settings/userSettings.ts:171-184` |
| [`rememberLastModel`](settings/userSettings.ts.md#interface-rememberLastModel) | function | ×4 | ×4 |  | `src/frontend/lib/settings/userSettings.ts:186-188` |
| [`UserSettings`](settings/userSettings.ts.md#interface-UserSettings) | interface | ×3 | ×4 |  | `src/frontend/lib/settings/userSettings.ts:13-35` |
| [`readDeviceSetting`](settings/deviceSettings.ts.md#interface-readDeviceSetting) | function | ×3 | ×5 | The value now, for event handlers whose rendered value may be stale. | `src/frontend/lib/settings/deviceSettings.ts:110-112` |
| [`useUserSettingsReady`](settings/userSettings.ts.md#interface-useUserSettingsReady) | function | ×3 | ×3 | False only on a browser's first visit, until the server answers. | `src/frontend/lib/settings/userSettings.ts:233-235` |
| [`PHONE_QUERY`](settings/phoneStart.ts.md#interface-PHONE_QUERY) | constant | ×1 | ×2 |  | `src/frontend/lib/settings/phoneStart.ts:4` |
| [`loadUserSettings`](settings/userSettings.ts.md#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server and follows their changes from then on; a change made meanwhile stays. | `src/frontend/lib/settings/userSettings.ts:137-161` |
| [`loadUserSettingsAtStart`](settings/userSettings.ts.md#interface-loadUserSettingsAtStart) | function | ×1 | ×1 | Loads the settings on the first call of an app start; a failed load leaves the cached ones. | `src/frontend/lib/settings/userSettings.ts:164-168` |
| [`phoneStartScript`](settings/phoneStart.ts.md#interface-phoneStartScript) | function | ×1 | ×1 | The inline script; `basePath` is the one the app is served at, `phoneStart` the phone UI's first page under it. | `src/frontend/lib/settings/phoneStart.ts:14-17` |
| [`writeDeviceSetting`](settings/deviceSettings.ts.md#interface-writeDeviceSetting) | function | ×1 | ×1 |  | `src/frontend/lib/settings/deviceSettings.ts:114-116` |

**`DEVICE_SETTINGS`** · `src/frontend/lib/settings/deviceSettings.ts:62-102` · constant · ×20 files · ×32 uses

```ts
export const DEVICE_SETTINGS
```

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:227-230` · function · ×13 files · ×25 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

**`useDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:119-123` · function · ×11 files · ×16 uses

```ts
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void]
```

The value and its setter, in sync across components and tabs.

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:171-184` · function · ×5 files · ×5 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting: shown at once and stored on the server, back to the server's value when storing fails.

**`rememberLastModel`** · `src/frontend/lib/settings/userSettings.ts:186-188` · function · ×4 files · ×4 uses

```ts
export function rememberLastModel(model: string)
```

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:13-35` · interface · ×3 files · ×4 uses

```ts
export interface UserSettings
```

**`readDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:110-112` · function · ×3 files · ×5 uses

```ts
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T
```

The value now, for event handlers whose rendered value may be stale.

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:233-235` · function · ×3 files · ×3 uses

```ts
export function useUserSettingsReady(): boolean
```

False only on a browser's first visit, until the server answers.

**`PHONE_QUERY`** · `src/frontend/lib/settings/phoneStart.ts:4` · constant · ×1 files · ×2 uses

```ts
export const PHONE_QUERY
```

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:137-161` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server and follows their changes from then on; a change made meanwhile stays.

**`loadUserSettingsAtStart`** · `src/frontend/lib/settings/userSettings.ts:164-168` · function · ×1 files · ×1 uses

```ts
export function loadUserSettingsAtStart()
```

Loads the settings on the first call of an app start; a failed load leaves the cached ones.

**`phoneStartScript`** · `src/frontend/lib/settings/phoneStart.ts:14-17` · function · ×1 files · ×1 uses

```ts
export function phoneStartScript(basePath: string, phoneStart: string): string
```

The inline script; `basePath` is the one the app is served at, `phoneStart` the phone UI's first page under it.

**`writeDeviceSetting`** · `src/frontend/lib/settings/deviceSettings.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T)
```
