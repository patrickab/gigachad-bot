# `src/frontend/lib/settings/userSettings.ts`

Per-user settings: the one registry of settings that follow the user to every device, stored on the server…

## Directory

- [`src/frontend/lib/settings/`](../settings.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)
- [`src/frontend/lib/storage.ts`](../storage.ts.md)

## Imported by

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../../features/chat/EnabledToolsContext.tsx.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](../../features/editor/diff/useDiffLayout.ts.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](../../features/pi/PlanTree.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/vitest.setup.ts`](../../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUserSetting`](#interface-useUserSetting) | function | ×8 | ×10 | One setting's value for the user and its setter; re-renders when it changes. | `src/frontend/lib/settings/userSettings.ts:153-156` |
| [`setUserSetting`](#interface-setUserSetting) | function | ×4 | ×4 | Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value. | `src/frontend/lib/settings/userSettings.ts:130-137` |
| [`useUserSettingsReady`](#interface-useUserSettingsReady) | function | ×2 | ×2 | A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers. | `src/frontend/lib/settings/userSettings.ts:159-161` |
| [`UserSettings`](#interface-UserSettings) | interface | ×1 | ×1 | Every per-user setting with the value it has for the user. | `src/frontend/lib/settings/userSettings.ts:15-30` |
| [`loadUserSettings`](#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions… | `src/frontend/lib/settings/userSettings.ts:109-127` |
| [`USER_SETTINGS_CACHE_KEY`](#interface-USER_SETTINGS_CACHE_KEY) | constant | ×0 | ×0 | Browser key of the cached copy; `app/layout.tsx` reads it before hydration. | `src/frontend/lib/settings/userSettings.ts:48` |
| [`USER_SETTING_DEFAULTS`](#interface-USER_SETTING_DEFAULTS) | constant | ×0 | ×0 |  | `src/frontend/lib/settings/userSettings.ts:34-45` |
| [`UserSettingName`](#interface-UserSettingName) | type | ×0 | ×0 |  | `src/frontend/lib/settings/userSettings.ts:32` |
| [`resetUserSettings`](#interface-resetUserSettings) | function | ×0 | ×0 | Forgets the in-memory copy: the next read starts again from the browser's cache. Tests call it between cases. | `src/frontend/lib/settings/userSettings.ts:140-145` |

<a id="interface-useUserSetting"></a>

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:153-156` · function · ×8 files · ×10 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

One setting's value for the user and its setter; re-renders when it changes.

<a id="interface-setUserSetting"></a>

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:130-137` · function · ×4 files · ×4 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value.

<a id="interface-useUserSettingsReady"></a>

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:159-161` · function · ×2 files · ×2 uses

```ts
export function useUserSettingsReady(): boolean
```

A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers.

<a id="interface-UserSettings"></a>

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:15-30` · interface · ×1 files · ×1 uses

```ts
export interface UserSettings
```

Every per-user setting with the value it has for the user.

<a id="interface-loadUserSettings"></a>

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:109-127` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions in this browser.

<a id="interface-USER_SETTINGS_CACHE_KEY"></a>

**`USER_SETTINGS_CACHE_KEY`** · `src/frontend/lib/settings/userSettings.ts:48` · constant · ×0 files · ×0 uses

```ts
export const USER_SETTINGS_CACHE_KEY
```

Browser key of the cached copy; `app/layout.tsx` reads it before hydration.

<a id="interface-USER_SETTING_DEFAULTS"></a>

**`USER_SETTING_DEFAULTS`** · `src/frontend/lib/settings/userSettings.ts:34-45` · constant · ×0 files · ×0 uses

```ts
export const USER_SETTING_DEFAULTS: UserSettings
```

<a id="interface-UserSettingName"></a>

**`UserSettingName`** · `src/frontend/lib/settings/userSettings.ts:32` · type · ×0 files · ×0 uses

```ts
export type UserSettingName
```

<a id="interface-resetUserSettings"></a>

**`resetUserSettings`** · `src/frontend/lib/settings/userSettings.ts:140-145` · function · ×0 files · ×0 uses

```ts
export function resetUserSettings()
```

Forgets the in-memory copy: the next read starts again from the browser's cache. Tests call it between cases.
