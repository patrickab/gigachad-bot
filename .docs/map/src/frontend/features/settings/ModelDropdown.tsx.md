# `src/frontend/features/settings/ModelDropdown.tsx`

The model picker: a dropdown with one tab per provider, plus the way into managing providers and default models.

On the desktop, chats and agent threads choose their model here; the phone has pickers of its own. The same popover switches to the "Manage models" view, and for an agent thread it can also offer a choice of harness (the agent program that runs the thread).

Consumes:
- The full model catalog, including the list of models the gateway does not offer and the user's saved provider tab order
- The picker groups of that catalog from the shared model helpers, which decide tabs, order and availability
- The conversation bar's decision on whether its left controls must shrink; outside such a bar the name stays expanded

Provides:
- Picking a catalog model also records it as the user's most recently used model
- Models the gateway reports as unavailable are left out of the pick list and of the default-model choices

Invariants:
- `models` must be the full catalog, because Manage models edits and saves it; narrowing the pick list goes through `pickModels` only

Facts:
- A proprietary harness's own model ids are not catalog selectors, so picking one is not remembered as the last model
- A settings view passed in by the caller replaces the provider admin entirely
- A row of a Pi model drops the provider segment, the tab already names it

## Directory

- [`src/frontend/features/settings/`](../settings.md)

## Imports

- [`src/frontend/components/ui/PopoverSelector.tsx`](../../components/ui/PopoverSelector.tsx.md)
- [`src/frontend/components/ui/Skeleton.tsx`](../../components/ui/Skeleton.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/features/settings/LazySettings.ts`](LazySettings.ts.md)
- [`src/frontend/features/settings/useModelSettings.tsx`](useModelSettings.tsx.md)
- [`src/frontend/hooks/usePreviewModels.ts`](../../hooks/usePreviewModels.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/models.ts`](../../lib/models.ts.md)
- [`src/frontend/lib/settings/userSettings.ts`](../../lib/settings/userSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HarnessChoice`](#interface-HarnessChoice) | interface | ×3 | ×10 | An agent thread's harness and the harnesses it may switch to. | `src/frontend/features/settings/ModelDropdown.tsx:19-23` |
| [`ModelDropdown`](#interface-ModelDropdown) | function | ×2 | ×5 |  | `src/frontend/features/settings/ModelDropdown.tsx:55-108` |

<a id="interface-HarnessChoice"></a>

**`HarnessChoice`** · `src/frontend/features/settings/ModelDropdown.tsx:19-23` · interface · ×3 files · ×10 uses

```tsx
export interface HarnessChoice
```

An agent thread's harness and the harnesses it may switch to.

<a id="interface-ModelDropdown"></a>

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:55-108` · function · ×2 files · ×5 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel: storedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", settingsView, harnessChoice }: ModelDropdownProps)
```
