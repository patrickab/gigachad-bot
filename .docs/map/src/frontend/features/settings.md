# `src/frontend/features/settings`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`LazySettings.ts`](settings/LazySettings.ts.md)               | ? |
| [`ModelDropdown.tsx`](settings/ModelDropdown.tsx.md)           | The model picker popover of chats and agent threads, with provider tabs, a harness switcher and Manage models. |
| [`ModelSettingsPanel.tsx`](settings/ModelSettingsPanel.tsx.md) | ? |
| [`ParamSlider.tsx`](settings/ParamSlider.tsx.md)               | ? |
| [`PiPackageGallery.tsx`](settings/PiPackageGallery.tsx.md)     | Pi package gallery of npm packages, see below; registry requests go to npm directly, outside the data layer. |
| [`PromptEditor.tsx`](settings/PromptEditor.tsx.md)             | Floating editor of prompt files: edit, reorder, create and delete, with `{{block}}` insertion. |
| [`ReasoningSelector.tsx`](settings/ReasoningSelector.tsx.md)   | The reasoning effort selector and the levels each model accepts. |
| [`ServerAddress.tsx`](settings/ServerAddress.tsx.md)           | The desktop app's server address and mode (contracts desktop-app, desktop-mode): the first-start prompt shown instead… |
| [`SettingsMenu.tsx`](settings/SettingsMenu.tsx.md)             | The sidebar's settings popover: system prompt, Deep Research tuning, display switches, the desktop app's server… |
| [`ThemeToggle.tsx`](settings/ThemeToggle.tsx.md)               | Light/dark theme toggle: the per-user `theme` setting. |
| [`useCompactLabel.ts`](settings/useCompactLabel.ts.md)         | ? |
| [`useModelSettings.tsx`](settings/useModelSettings.tsx.md)     | State of the model admin view, kept for the dropdown's lifetime, and its save error line. |

## Imports from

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
- [`src/frontend/features/learn/`](learn.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessChoice`](settings/ModelDropdown.tsx.md#interface-HarnessChoice) | interface | ×3 | ×10 | An agent thread's harness and the harnesses it may switch to. | `src/frontend/features/settings/ModelDropdown.tsx:17-21` |
| [`ModelDropdown`](settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×3 | ×7 |  | `src/frontend/features/settings/ModelDropdown.tsx:80-130` |
| [`ReasoningSelector`](settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×3 | ×3 |  | `src/frontend/features/settings/ReasoningSelector.tsx:44-60` |
| [`LazyPiPackageGallery`](settings/LazySettings.ts.md#interface-LazyPiPackageGallery) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:16-19` |
| [`LazyPromptEditor`](settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's… | `src/frontend/features/settings/LazySettings.ts:6-9` |
| [`ServerAddressPrompt`](settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:54-67` |
| [`SettingsMenu`](settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:71-279` |
| [`ThemeToggle`](settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×5 |  | `src/frontend/features/settings/ThemeToggle.tsx:10-32` |
| [`effectiveReasoningEffort`](settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:38-42` |
| [`useReasoningLevels`](settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:28-30` |

**`HarnessChoice`** · `src/frontend/features/settings/ModelDropdown.tsx:17-21` · interface · ×3 files · ×10 uses

```tsx
export interface HarnessChoice
```

An agent thread's harness and the harnesses it may switch to.

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:80-130` · function · ×3 files · ×7 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn, settingsView, harnessChoice }: ModelDropdownProps)
```

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:44-60` · function · ×3 files · ×3 uses

```tsx
export function ReasoningSelector({ levels, reasoningEffort, onReasoningChange, placement = "above" }: ReasoningSelectorProps)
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

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:71-279` · function · ×1 files · ×1 uses

```tsx
export function SettingsMenu({
  prompts,
  config,
  onConfigChange,
  onEditPrompts,
  onOpenPackages,
  models,
  researchEnabled,
}: SettingsMenuProps)
```

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:10-32` · function · ×1 files · ×5 uses

```tsx
export function ThemeToggle()
```

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:38-42` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks (e.g. `xhigh`) -> `medium`, which every reasoning model offers
 - Levels still loading -> stored effort, the backend drops unsupported params

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:28-30` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading.
