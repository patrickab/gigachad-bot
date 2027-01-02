# `src/frontend/features/settings/LazySettings.ts`

Loads the settings menu's windows and the model settings on demand, outside the start page's bundle.

Consumes:
- The store's window and its list of tabs, from `features/store/`
- The prompt editor, model settings, machines window and vault access window of `features/settings/`

Provides:
- On-demand versions of these views, rendered in the browser only
- The list of windows with a menu row of their own, each with label and icon (store, gigachad network, passkeys and secrets); the settings menu shows them to logins with host access
- The store already filled with the app's tabs: a caller passes only what happens on closing

Invariants:
- Start-page code reaches these views only through this file: a static import of one puts it back into the start page's bundle

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/features/settings/MachinesWindow.tsx`](MachinesWindow.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/PromptEditor.tsx`](PromptEditor.tsx.md)
- [`src/frontend/features/settings/VaultAccessWindow.tsx`](VaultAccessWindow.tsx.md)
- [`src/frontend/features/store/StoreWindow.tsx`](../store/StoreWindow.tsx.md)
- [`src/frontend/features/store/storeTabs.ts`](../store/storeTabs.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](../../app/_components/AppChrome.tsx.md)
- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](ModelDropdown.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SettingsWindow`](#interface-SettingsWindow) | interface | ×3 | ×3 | A window the settings menu opens over the app. | `src/frontend/features/settings/LazySettings.ts:9-11` |
| [`LazyModelSettingsPanel`](#interface-LazyModelSettingsPanel) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:18-21` |
| [`PROMPT_EDITOR_WINDOW`](#interface-PROMPT_EDITOR_WINDOW) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:23-28` |
| [`SETTINGS_PLACES`](#interface-SETTINGS_PLACES) | constant | ×1 | ×1 | The windows with a row of their own in the menu, for logins with host access. | `src/frontend/features/settings/LazySettings.ts:31-59` |

<a id="interface-SettingsWindow"></a>

**`SettingsWindow`** · `src/frontend/features/settings/LazySettings.ts:9-11` · interface · ×3 files · ×3 uses

```ts
export interface SettingsWindow
```

A window the settings menu opens over the app.

<a id="interface-LazyModelSettingsPanel"></a>

**`LazyModelSettingsPanel`** · `src/frontend/features/settings/LazySettings.ts:18-21` · constant · ×1 files · ×1 uses

```ts
export const LazyModelSettingsPanel
```

<a id="interface-PROMPT_EDITOR_WINDOW"></a>

**`PROMPT_EDITOR_WINDOW`** · `src/frontend/features/settings/LazySettings.ts:23-28` · constant · ×1 files · ×1 uses

```ts
export const PROMPT_EDITOR_WINDOW: SettingsWindow
```

<a id="interface-SETTINGS_PLACES"></a>

**`SETTINGS_PLACES`** · `src/frontend/features/settings/LazySettings.ts:31-59` · constant · ×1 files · ×1 uses

```ts
export const SETTINGS_PLACES: readonly SettingsPlace[]
```

The windows with a row of their own in the menu, for logins with host access.
