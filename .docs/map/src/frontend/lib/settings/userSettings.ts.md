# `src/frontend/lib/settings/userSettings.ts`

Registry of the settings that follow the user to every device, such as theme and default model, stored on the server.

Components read and change settings here; a change shows at once and is then saved to the server. An open page also follows changes made in another tab or on another device. A copy is cached in the browser so the page's startup script can apply theme and glass look before the first paint.

Consumes:
- The backend's `/api/settings`, which returns only what the user changed
- Browser keys older versions used for these settings, imported once
- The browser's `storage` and `visibilitychange` events, to learn of changes made elsewhere

Provides:
- Each setting's value with its default filled in, re-rendering readers when it changes
- Another tab's change at once, another device's when the page becomes visible, for any page with a subscribed reader and no wiring of its own
- A load that runs only on the first call of an app start, for UIs without a settings provider
- A ready flag, false only on a browser's first visit until a value arrives
- The cache key the app layout's startup script reads before hydration

Invariants:
- Defaults live only here: the server never knows them
- A load never replaces a value whose store is unanswered when it starts or that changes while it is in flight, except a change whose save failed before the load answered
- Adopting another tab's cache never writes the cache, or two tabs would answer each other's events
- During the import of old keys, a value already on the server wins

State:
- One module-level copy of the stored settings with its listeners
- The names of the stores the server has not answered yet
- Browser cache under `user-settings`
- Theme and glass as classes on the `<html>` element

Facts:
- A failed save is not reported: it reloads the settings, so the change reverts to the server's value
- When the reload after a failed save fails too, the unsaved value stays shown and cached until the next successful load
- A visibility change while a load is in flight starts no second load
- A stored null counts as unset and gives the default
- Old keys are read only on a browser without a cache and removed after a successful load
- A setting changed before the first load succeeds writes the cache, so if that load fails the next page visit no longer uploads the old keys' values
- Resetting the in-memory copy, which tests do between cases, keeps the subscribed listeners and lets the load at start run again

## Directory

- [`src/frontend/lib/settings/`](../settings.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../client/index.ts.md)
- [`src/frontend/lib/storage.ts`](../storage.ts.md)
- [`src/frontend/lib/theme/customTheme.ts`](../theme/customTheme.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](../../features/chat/useEnabledTools.ts.md)
- [`src/frontend/features/chat/useSeedModel.ts`](../../features/chat/useSeedModel.ts.md)
- [`src/frontend/features/editor/diff/useDiffLayout.ts`](../../features/editor/diff/useDiffLayout.ts.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/factory/panel/PlanTree.tsx`](../../features/factory/panel/PlanTree.tsx.md)
- [`src/frontend/features/mobile/MobileScreen.tsx`](../../features/mobile/MobileScreen.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../../features/mobile/new/NewSession.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../../features/pi/PiTopBar.tsx.md)
- [`src/frontend/features/pi/useThreadFactory.tsx`](../../features/pi/useThreadFactory.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/features/settings/ThemeSection.tsx`](../../features/settings/ThemeSection.tsx.md)
- [`src/frontend/features/settings/ThemeToggle.tsx`](../../features/settings/ThemeToggle.tsx.md)
- [`src/frontend/vitest.setup.ts`](../../vitest.setup.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUserSetting`](#interface-useUserSetting) | function | ×14 | ×20 | One setting's value for the user and its setter; re-renders when it changes. | `src/frontend/lib/settings/userSettings.ts:224-227` |
| [`setUserSetting`](#interface-setUserSetting) | function | ×5 | ×5 | Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value. | `src/frontend/lib/settings/userSettings.ts:167-180` |
| [`rememberLastModel`](#interface-rememberLastModel) | function | ×4 | ×4 | Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing. | `src/frontend/lib/settings/userSettings.ts:183-185` |
| [`useUserSettingsReady`](#interface-useUserSettingsReady) | function | ×2 | ×2 | A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers. | `src/frontend/lib/settings/userSettings.ts:230-232` |
| [`UserSettings`](#interface-UserSettings) | interface | ×1 | ×1 | Every per-user setting with the value it has for the user. | `src/frontend/lib/settings/userSettings.ts:18-37` |
| [`loadUserSettings`](#interface-loadUserSettings) | function | ×1 | ×1 | Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions… | `src/frontend/lib/settings/userSettings.ts:135-157` |
| [`loadUserSettingsAtStart`](#interface-loadUserSettingsAtStart) | function | ×1 | ×1 | Loads the settings on the first call of an app start; a failed load leaves the cached ones. | `src/frontend/lib/settings/userSettings.ts:160-164` |
| [`USER_SETTINGS_CACHE_KEY`](#interface-USER_SETTINGS_CACHE_KEY) | constant | ×0 | ×0 | Browser key of the cached copy; `app/layout.tsx` reads it before hydration. | `src/frontend/lib/settings/userSettings.ts:57` |
| [`USER_SETTING_DEFAULTS`](#interface-USER_SETTING_DEFAULTS) | constant | ×0 | ×0 |  | `src/frontend/lib/settings/userSettings.ts:41-54` |
| [`UserSettingName`](#interface-UserSettingName) | type | ×0 | ×0 |  | `src/frontend/lib/settings/userSettings.ts:39` |
| [`resetUserSettings`](#interface-resetUserSettings) | function | ×0 | ×0 | Forgets the in-memory copy: the next read starts again from the browser's cache. Tests call it between cases. | `src/frontend/lib/settings/userSettings.ts:188-196` |

<a id="interface-useUserSetting"></a>

**`useUserSetting`** · `src/frontend/lib/settings/userSettings.ts:224-227` · function · ×14 files · ×20 uses

```ts
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void]
```

One setting's value for the user and its setter; re-renders when it changes.

<a id="interface-setUserSetting"></a>

**`setUserSetting`** · `src/frontend/lib/settings/userSettings.ts:167-180` · function · ×5 files · ×5 uses

```ts
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K])
```

Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value.

<a id="interface-rememberLastModel"></a>

**`rememberLastModel`** · `src/frontend/lib/settings/userSettings.ts:183-185` · function · ×4 files · ×4 uses

```ts
export function rememberLastModel(model: string)
```

Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing.

<a id="interface-useUserSettingsReady"></a>

**`useUserSettingsReady`** · `src/frontend/lib/settings/userSettings.ts:230-232` · function · ×2 files · ×2 uses

```ts
export function useUserSettingsReady(): boolean
```

A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers.

<a id="interface-UserSettings"></a>

**`UserSettings`** · `src/frontend/lib/settings/userSettings.ts:18-37` · interface · ×1 files · ×1 uses

```ts
export interface UserSettings
```

Every per-user setting with the value it has for the user.

<a id="interface-loadUserSettings"></a>

**`loadUserSettings`** · `src/frontend/lib/settings/userSettings.ts:135-157` · function · ×1 files · ×1 uses

```ts
export function loadUserSettings(): Promise<void>
```

Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions in this browser.

<a id="interface-loadUserSettingsAtStart"></a>

**`loadUserSettingsAtStart`** · `src/frontend/lib/settings/userSettings.ts:160-164` · function · ×1 files · ×1 uses

```ts
export function loadUserSettingsAtStart()
```

Loads the settings on the first call of an app start; a failed load leaves the cached ones.

<a id="interface-USER_SETTINGS_CACHE_KEY"></a>

**`USER_SETTINGS_CACHE_KEY`** · `src/frontend/lib/settings/userSettings.ts:57` · constant · ×0 files · ×0 uses

```ts
export const USER_SETTINGS_CACHE_KEY
```

Browser key of the cached copy; `app/layout.tsx` reads it before hydration.

<a id="interface-USER_SETTING_DEFAULTS"></a>

**`USER_SETTING_DEFAULTS`** · `src/frontend/lib/settings/userSettings.ts:41-54` · constant · ×0 files · ×0 uses

```ts
export const USER_SETTING_DEFAULTS: UserSettings
```

<a id="interface-UserSettingName"></a>

**`UserSettingName`** · `src/frontend/lib/settings/userSettings.ts:39` · type · ×0 files · ×0 uses

```ts
export type UserSettingName
```

<a id="interface-resetUserSettings"></a>

**`resetUserSettings`** · `src/frontend/lib/settings/userSettings.ts:188-196` · function · ×0 files · ×0 uses

```ts
export function resetUserSettings()
```

Forgets the in-memory copy: the next read starts again from the browser's cache. Tests call it between cases.
