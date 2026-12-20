# `src/frontend/features/settings`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                           | Description |
| -------------------------------------------------------------- | --- |
| [`LazySettings.ts`](settings/LazySettings.ts.md)               | ? |
| [`ModelDropdown.tsx`](settings/ModelDropdown.tsx.md)           | ? |
| [`ModelSettingsPanel.tsx`](settings/ModelSettingsPanel.tsx.md) | ? |
| [`ParamSlider.tsx`](settings/ParamSlider.tsx.md)               | ? |
| [`PiPackageGallery.tsx`](settings/PiPackageGallery.tsx.md)     | ? |
| [`PromptEditor.tsx`](settings/PromptEditor.tsx.md)             | ? |
| [`ReasoningSelector.tsx`](settings/ReasoningSelector.tsx.md)   | ? |
| [`ServerAddress.tsx`](settings/ServerAddress.tsx.md)           | The desktop app's server address (contract desktop-app): the first-start prompt shown instead of the app… |
| [`SettingsMenu.tsx`](settings/SettingsMenu.tsx.md)             | The sidebar's settings popover: system prompt, Deep Research tuning, display switches, the desktop app's server… |
| [`ThemeToggle.tsx`](settings/ThemeToggle.tsx.md)               | ? |
| [`useCompactLabel.ts`](settings/useCompactLabel.ts.md)         | ? |
| [`useModelSettings.tsx`](settings/useModelSettings.tsx.md)     | ? |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/backend/`](../lib/backend.md)
- [`src/frontend/lib/backend/api/`](../lib/backend/api.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/learn/`](learn.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelDropdown`](settings/ModelDropdown.tsx.md#interface-ModelDropdown) | function | ×3 | ×7 |  | `src/frontend/features/settings/ModelDropdown.tsx:67-112` |
| [`ReasoningSelector`](settings/ReasoningSelector.tsx.md#interface-ReasoningSelector) | function | ×3 | ×3 |  | `src/frontend/features/settings/ReasoningSelector.tsx:43-59` |
| [`LazyPiPackageGallery`](settings/LazySettings.ts.md#interface-LazyPiPackageGallery) | constant | ×1 | ×1 |  | `src/frontend/features/settings/LazySettings.ts:16-19` |
| [`LazyPromptEditor`](settings/LazySettings.ts.md#interface-LazyPromptEditor) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: these open on demand, a static import would put them in the start page's… | `src/frontend/features/settings/LazySettings.ts:6-9` |
| [`ServerAddressPrompt`](settings/ServerAddress.tsx.md#interface-ServerAddressPrompt) | function | ×1 | ×1 | Full-window prompt for the server address, shown by the desktop app before it reaches any backend. | `src/frontend/features/settings/ServerAddress.tsx:52-65` |
| [`SettingsMenu`](settings/SettingsMenu.tsx.md#interface-SettingsMenu) | function | ×1 | ×1 |  | `src/frontend/features/settings/SettingsMenu.tsx:71-278` |
| [`ThemeToggle`](settings/ThemeToggle.tsx.md#interface-ThemeToggle) | function | ×1 | ×5 |  | `src/frontend/features/settings/ThemeToggle.tsx:9-36` |
| [`effectiveReasoningEffort`](settings/ReasoningSelector.tsx.md#interface-effectiveReasoningEffort) | function | ×1 | ×1 | Effort actually used for the model, derived so the stored choice survives model switches. | `src/frontend/features/settings/ReasoningSelector.tsx:37-41` |
| [`useReasoningLevels`](settings/ReasoningSelector.tsx.md#interface-useReasoningLevels) | function | ×1 | ×1 | Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading. | `src/frontend/features/settings/ReasoningSelector.tsx:27-29` |

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:67-112` · function · ×3 files · ×7 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn }: ModelDropdownProps)
```

**`ReasoningSelector`** · `src/frontend/features/settings/ReasoningSelector.tsx:43-59` · function · ×3 files · ×3 uses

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

**`ServerAddressPrompt`** · `src/frontend/features/settings/ServerAddress.tsx:52-65` · function · ×1 files · ×1 uses

```tsx
export function ServerAddressPrompt()
```

Full-window prompt for the server address, shown by the desktop app before it reaches any backend.

**`SettingsMenu`** · `src/frontend/features/settings/SettingsMenu.tsx:71-278` · function · ×1 files · ×1 uses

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

**`ThemeToggle`** · `src/frontend/features/settings/ThemeToggle.tsx:9-36` · function · ×1 files · ×5 uses

```tsx
export function ThemeToggle()
```

**`effectiveReasoningEffort`** · `src/frontend/features/settings/ReasoningSelector.tsx:37-41` · function · ×1 files · ×1 uses

```tsx
export function effectiveReasoningEffort(levels: string[] | undefined, storedEffort: string): string
```

Effort actually used for the model, derived so the stored choice survives model switches.

 - Model can't reason -> `none`, stored effort untouched for the next reasoning model
 - Level the model lacks (e.g. `xhigh`) -> `medium`, which every reasoning model offers
 - Levels still loading -> stored effort, the backend drops unsupported params

**`useReasoningLevels`** · `src/frontend/features/settings/ReasoningSelector.tsx:27-29` · function · ×1 files · ×1 uses

```tsx
export function useReasoningLevels(model: string): string[] | undefined
```

Reasoning levels `model` accepts, `[]` when it can't reason, undefined while loading.
