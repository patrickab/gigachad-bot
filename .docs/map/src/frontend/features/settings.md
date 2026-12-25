# `src/frontend/features/settings`

The app's settings: models, reasoning, providers, system prompts, theme, server address, Pi packages and machines.

Holds the controls with which the user decides which model answers, how much it reasons and how the app behaves. Two entry points lead to most of it: the settings menu in the sidebar, and the model picker that the desktop's chats and agent threads use; the phone has pickers of its own. The settings menu opens the prompt editor and, for users with host access, the gallery of Pi packages (extensions for the Pi coding agent) and the window of the machines in the gigachad network. The model picker switches in place to the "Manage models" view and holds that view's state: provider and model changes are saved at once, while edited default models are saved only when the picker closes. For an agent thread whose harness (agent program) brings only its own models, the caller puts a list of these in place of that view.

## Boundaries

- Start-page code reaches the prompt editor, the "Manage models" view, the package gallery and the machines window through the on-demand loader: a static import puts them into the start page's bundle
- The desktop app's server address prompt must not call the backend: it shows before any server is known

## Where to change

- Add a switch or option to the settings menu: `src/frontend/features/settings/SettingsMenu.tsx`
- Change how providers or default models are edited and when they are saved: `src/frontend/features/settings/ModelSettingsPanel.tsx`, `src/frontend/features/settings/useModelSettings.tsx`
- Change how the picker groups and lists models, or shows the harness choice its caller hands it: `src/frontend/features/settings/ModelDropdown.tsx`
- Change which effort is sent when a model lacks the user's chosen level: `src/frontend/features/settings/ReasoningSelector.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`LazySettings.ts`](settings/LazySettings.ts.md)               | Loads the prompt editor, model settings and Pi package gallery on demand, outside the start page's bundle. |
| [`MachinesWindow.tsx`](settings/MachinesWindow.tsx.md)         | The gigachad network (`/api/machines`): the map of its machines, below it the settings of the selected one. |
| [`ModelDropdown.tsx`](settings/ModelDropdown.tsx.md)           | The model picker: a dropdown with one tab per provider, plus the way into managing providers and default models. |
| [`ModelSettingsPanel.tsx`](settings/ModelSettingsPanel.tsx.md) | The "Manage models" view: add and remove model providers and models, pick Pi models, set the default models. |
| [`NetworkMap.tsx`](settings/NetworkMap.tsx.md)                 | The gigachad network as a read-only React Flow surface: this host in the middle, the workhorses left of it, the other… |
| [`ParamSlider.tsx`](settings/ParamSlider.tsx.md)               | A labelled slider for whole-number settings, showing the current value. |
| [`PiPackageGallery.tsx`](settings/PiPackageGallery.tsx.md)     | Window for browsing Pi extension packages on npm, seeing which are installed and copying the install command. |
| [`PromptEditor.tsx`](settings/PromptEditor.tsx.md)             | Window for managing system prompts: edit, create, reorder and delete them, and insert reusable text blocks. |
| [`ReasoningSelector.tsx`](settings/ReasoningSelector.tsx.md)   | The control for how much a model should reason, and the rule for which effort level a model actually gets. |
| [`ServerAddress.tsx`](settings/ServerAddress.tsx.md)           | The desktop app's server settings: the first-start prompt for the server address and the rows to change it or dev mode. |
| [`SettingsMenu.tsx`](settings/SettingsMenu.tsx.md)             | The settings menu in the sidebar: system prompt, Deep Research and web search options, display switches, host actions. |
| [`ThemeToggle.tsx`](settings/ThemeToggle.tsx.md)               | The button that switches the app between light and dark theme. |
| [`useCompactLabel.ts`](settings/useCompactLabel.ts.md)         | Decides whether the model picker's name must collapse because it would cover the chat column. |
| [`useModelSettings.tsx`](settings/useModelSettings.tsx.md)     | Holds the state of the "Manage models" view and saves its changes, with the line showing a failed save. |

## Imports from

- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessChoice`](settings/ModelDropdown.tsx.md#interface-HarnessChoice) | interface | ×3 | ×10 | An agent thread's harness and the harnesses it may switch to. | `src/frontend/features/settings/ModelDropdown.tsx:17-21` |
| [`ModelDropdown`](settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×2 | ×5 |  | `src/frontend/features/settings/ModelDropdown.tsx:80-130` |
| [`ReasoningSelector`](settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×2 | ×2 |  | `src/frontend/features/settings/ReasoningSelector.tsx:49-65` |
| [`LazyMachinesWindow`](settings/LazySettings.ts.md#interface-LazyMachinesWindow) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:21-24` |
| [`LazyPiPackageGallery`](settings/LazySettings.ts.md#interface-LazyPiPackageGallery) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:16-19` |
| [`LazyPromptEditor`](settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's… | `src/frontend/features/settings/LazySettings.ts:6-9` |
| [`ServerAddressPrompt`](settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:54-67` |
| [`SettingsMenu`](settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:76-304` |
| [`ThemeToggle`](settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×4 |  | `src/frontend/features/settings/ThemeToggle.tsx:10-32` |
| [`effectiveReasoningEffort`](settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:42-47` |
| [`useReasoningLevels`](settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:32-34` |

**`HarnessChoice`** · `src/frontend/features/settings/ModelDropdown.tsx:17-21` · interface · ×3 files · ×10 uses

```tsx
export interface HarnessChoice
```

An agent thread's harness and the harnesses it may switch to.

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:80-130` · function · ×2 files · ×5 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn, settingsView, harnessChoice }: ModelDropdownProps)
```

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:49-65` · function · ×2 files · ×2 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange, placement = "above" }: ReasoningSelectorProps)
```

**`LazyMachinesWindow`** · `src/frontend/features/settings/LazySettings.ts:21-24` · constant · ×1 files · ×1 uses

```ts
export const LazyMachinesWindow
```

**`LazyPiPackageGallery`** · `src/frontend/features/settings/LazySettings.ts:16-19` · constant · ×1 files · ×1 uses

```ts
export const LazyPiPackageGallery
```

**`LazyPromptEditor`** · `src/frontend/features/settings/LazySettings.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyPromptEditor
```

Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's bundle.

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:54-67` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Full-window prompt for the server address, shown by the desktop app before it reaches any backend.

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:76-304` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenPackages,
  onOpenMachines,
  models,
  researchEnabled,
  searchEnabled,
}: SettingsMenuProps)
```

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:10-32` · function · ×1 files · ×4 uses

```tsx
export function ThemeToggle()
```

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:42-47` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks -> `medium` if offered, else the next higher offered level, else the next lower one
 - Levels still loading -> stored effort, the backend drops unsupported params

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:32-34` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading.
