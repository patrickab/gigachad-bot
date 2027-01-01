# `src/frontend/features/settings`

The app's settings: models, reasoning, providers, system prompts, theme, server address and machines.

Holds the controls with which the user decides which model answers, how much it reasons and how the app behaves. Two entry points lead to most of it: the settings menu in the sidebar, and the model picker that the desktop's chats and agent threads use; the phone has pickers of its own. The settings menu opens the prompt editor and, for users with host access, the store (the window of `features/store/` for browsing what can be installed) and the window of the machines in the gigachad network. The model picker switches in place to the "Manage models" view and holds that view's state: provider and model changes are saved at once, while edited default models are saved only when the picker closes. With host access that view also shows which model providers of the coding agent Pi are signed in and signs in and out of them through `features/sign-in/`, after which Pi's models are read again. For an agent thread whose harness (agent program) brings only its own models, the caller puts a list of these in place of that view.

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`LazySettings.ts`](settings/LazySettings.ts.md)               | Loads the prompt editor, model settings, store and machines window on demand, outside the start page's bundle. |
| [`MachinesWindow.tsx`](settings/MachinesWindow.tsx.md)         | Window showing the user's network of machines and the settings of each. |
| [`ModelDropdown.tsx`](settings/ModelDropdown.tsx.md)           | The model picker: a dropdown with one tab per provider, plus the way into managing providers and default models. |
| [`ModelSettingsPanel.tsx`](settings/ModelSettingsPanel.tsx.md) | The "Manage models" view: model providers and models, Pi picks with their sign-ins, and the default models. |
| [`NetworkMap.tsx`](settings/NetworkMap.tsx.md)                 | Draws the user's machines as a read-only map showing each one's state and free resources. |
| [`PromptEditor.tsx`](settings/PromptEditor.tsx.md)             | Window for managing system prompts: edit, create, reorder and delete them, and insert reusable text blocks. |
| [`ReasoningSelector.tsx`](settings/ReasoningSelector.tsx.md)   | The control for how much a model should reason, and the rule for which effort level a model actually gets. |
| [`ServerAddress.tsx`](settings/ServerAddress.tsx.md)           | The desktop app's server settings: the first-start prompt for the server address and the rows to change it or dev mode. |
| [`SettingsMenu.tsx`](settings/SettingsMenu.tsx.md)             | The settings menu in the sidebar: system prompt, web search guidance, theme, display switches and host actions. |
| [`ThemeSection.tsx`](settings/ThemeSection.tsx.md)             | The theme part of the settings menu: presets, accent colour and surface brightness, previewed on the whole app. |
| [`ThemeToggle.tsx`](settings/ThemeToggle.tsx.md)               | The button that switches the app between light and dark theme. |
| [`VaultAccessWindow.tsx`](settings/VaultAccessWindow.tsx.md)   | The "Passkeys and secrets" window: what agents may use of Bitwarden and 1Password, on every host of the gigachad… |
| [`useModelSettings.tsx`](settings/useModelSettings.tsx.md)     | Holds the state of the "Manage models" view and saves its changes, with the line showing a failed save. |

## Imports from

- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/sign-in/`](sign-in.md)
- [`src/frontend/features/store/`](store.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/lib/theme/`](../lib/theme.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/m/`](../app/m.md)
- [`src/frontend/features/mobile/sessions/`](mobile/sessions.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessChoice`](settings/ModelDropdown.tsx.md#interface-HarnessChoice) | interface | ×3 | ×10 |  | `src/frontend/features/settings/ModelDropdown.tsx:17-21` |
| [`ModelDropdown`](settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×2 | ×5 |  | `src/frontend/features/settings/ModelDropdown.tsx:49-101` |
| [`ReasoningSelector`](settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×2 | ×2 |  | `src/frontend/features/settings/ReasoningSelector.tsx:44-60` |
| [`LazyMachinesWindow`](settings/LazySettings.ts.md#interface-LazyMachinesWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:30-33` |
| [`LazyPromptEditor`](settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:7-10` |
| [`LazyStoreWindow`](settings/LazySettings.ts.md#interface-LazyStoreWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:17-23` |
| [`LazyVaultAccessWindow`](settings/LazySettings.ts.md#interface-LazyVaultAccessWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:25-28` |
| [`ServerAddressForm`](settings/ServerAddress.tsx.md#interface-ServerAddressForm) | function | ×1 | ×1 |  | `src/frontend/features/settings/ServerAddress.tsx:16-42` |
| [`ServerAddressGate`](settings/ServerAddress.tsx.md#interface-ServerAddressGate) | function | ×1 | ×2 | Client only: the prerender knows no platform | `src/frontend/features/settings/ServerAddress.tsx:50-52` |
| [`ServerAddressPrompt`](settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Renders before any backend is known: must not call one | `src/frontend/features/settings/ServerAddress.tsx:55-68` |
| [`SettingsMenu`](settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:67-257` |
| [`ThemeToggle`](settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×7 |  | `src/frontend/features/settings/ThemeToggle.tsx:10-32` |
| [`effectiveReasoningEffort`](settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | The effort the model runs at; the stored choice stays as it is for the next model. | `src/frontend/features/settings/ReasoningSelector.tsx:37-42` |
| [`isServerAddressMissing`](settings/ServerAddress.tsx.md#interface-isServerAddressMissing) | function | ×1 | ×2 | While true, nothing may call the backend | `src/frontend/features/settings/ServerAddress.tsx:45-47` |
| [`useReasoningLevels`](settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | `[]` when `model` can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:27-29` |

**`HarnessChoice`** · `src/frontend/features/settings/ModelDropdown.tsx:17-21` · interface · ×3 files · ×10 uses

```tsx
export interface HarnessChoice
```

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:49-101` · function · ×2 files · ×5 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel: storedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, settingsView, harnessChoice }: ModelDropdownProps)
```

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:44-60` · function · ×2 files · ×2 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange }: ReasoningSelectorProps)
```

**`LazyMachinesWindow`** · `src/frontend/features/settings/LazySettings.ts:30-33` · constant · ×1 files · ×1 uses

```ts
export const LazyMachinesWindow
```

**`LazyPromptEditor`** · `src/frontend/features/settings/LazySettings.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyPromptEditor
```

**`LazyStoreWindow`** · `src/frontend/features/settings/LazySettings.ts:17-23` · constant · ×1 files · ×1 uses

```ts
export const LazyStoreWindow
```

**`LazyVaultAccessWindow`** · `src/frontend/features/settings/LazySettings.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazyVaultAccessWindow
```

**`ServerAddressForm`** · `src/frontend/features/settings/ServerAddress.tsx:16-42` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressForm({ initialAddress, autoFocus }: { initialAddress: string; autoFocus?: boolean })
```

**`ServerAddressGate`** · `src/frontend/features/settings/ServerAddress.tsx:50-52` · function · ×1 files · ×2 uses

```tsx
export function ServerAddressGate({ children }: { children: ReactNode })
```

Client only: the prerender knows no platform

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:55-68` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Renders before any backend is known: must not call one

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:67-257` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenStore,
  onOpenMachines,
  onOpenVaultAccess,
  searchEnabled,
}: SettingsMenuProps)
```

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:10-32` · function · ×1 files · ×7 uses

```tsx
export function ThemeToggle()
```

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:37-42` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

The effort the model runs at; the stored choice stays as it is for the next model.

 - Model can't reason -> `none`
 - Level the model lacks -> `medium` if offered, else the next higher offered level, else the next lower one
 - Levels still loading -> stored effort

**`isServerAddressMissing`** · `src/frontend/features/settings/ServerAddress.tsx:45-47` · function · ×1 files · ×2 uses

```tsx
export function isServerAddressMissing(): boolean
```

While true, nothing may call the backend

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

`[]` when `model` can't reason, undefined while loading.
