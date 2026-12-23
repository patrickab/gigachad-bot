# `src/frontend/features/settings/ModelDropdown.tsx`

The model picker popover of chats and agent threads, with provider tabs, a harness switcher and Manage models.

Used by the Pi top bar and the workspace surface. Its pick list is the model catalog, optionally narrowed by `pickModels` to what a harness offers.

Consumes:
- `ModelsResponse` catalog (providers, tab order) and a `selectedModel` selector from the caller
- `harnessChoice` {harness, harnesses, onHarness} built by `threadModelControls` / `useLaunchHarness`
- `rememberLastModel` (user setting `last_model`)

Provides:
- `ModelDropdown` component
- `HarnessChoice` type

Invariants:
- The harness switcher shows only when `harnessChoice.harnesses.length > 1` (`switcher=` prop, ~line 120); with one selectable harness (Pi only) it is absent
- A pick is remembered as `last_model` only when it is one of the catalog's selectors; a proprietary harness's own model ids are never stored there

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../../components/ui/Skeleton.tsx.md)
- [`src/frontend/components/ui/TopBarFit.tsx`](../../components/ui/TopBarFit.tsx.md)
- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)
- [`src/frontend/features/settings/useCompactLabel.ts`](useCompactLabel.ts.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](useModelSettings.tsx.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/learn/LearnModel.tsx`](../learn/LearnModel.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessChoice`](#interface-HarnessChoice) | interface | ×3 | ×10 | An agent thread's harness and the harnesses it may switch to. | `src/frontend/features/settings/ModelDropdown.tsx:17-21` |
| [`ModelDropdown`](#interface-ModelDropdown) | function | ×3 | ×7 |  | `src/frontend/features/settings/ModelDropdown.tsx:80-130` |

<a id="interface-HarnessChoice"></a>

**`HarnessChoice`** · `src/frontend/features/settings/ModelDropdown.tsx:17-21` · interface · ×3 files · ×10 uses

```tsx
export interface HarnessChoice
```

An agent thread's harness and the harnesses it may switch to.

<a id="interface-ModelDropdown"></a>

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:80-130` · function · ×3 files · ×7 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn, settingsView, harnessChoice }: ModelDropdownProps)
```
