# `src/frontend/features/settings/ModelDropdown.tsx`

?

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
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/learn/LearnModel.tsx`](../learn/LearnModel.tsx.md)
- [`src/frontend/features/pi/PiTopBar.tsx`](../pi/PiTopBar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelDropdown`](#interface-ModelDropdown) | function | ×3 | ×7 |  | `src/frontend/features/settings/ModelDropdown.tsx:67-112` |

<a id="interface-ModelDropdown"></a>

**`ModelDropdown`** · `src/frontend/features/settings/ModelDropdown.tsx:67-112` · function · ×3 files · ×7 uses

```tsx
export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn }: ModelDropdownProps)
```
