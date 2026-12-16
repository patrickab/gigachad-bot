# `src/frontend/components/ui/PopoverSelector.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](IconButton.tsx.md)
- [`src/frontend/components/ui/PillPopover.tsx`](PillPopover.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/ArchiveSelector.tsx`](../../features/navigation/ArchiveSelector.tsx.md)
- [`src/frontend/features/notebook/NotebookToolbar.tsx`](../../features/notebook/NotebookToolbar.tsx.md)
- [`src/frontend/features/settings/ModelDropdown.tsx`](../../features/settings/ModelDropdown.tsx.md)
- [`src/frontend/features/settings/ReasoningSelector.tsx`](../../features/settings/ReasoningSelector.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PopoverSelector`](#interface-PopoverSelector) | function | ×4 | ×4 |  | `src/frontend/components/ui/PopoverSelector.tsx:64-148` |

<a id="interface-PopoverSelector"></a>

**`PopoverSelector`** · `src/frontend/components/ui/PopoverSelector.tsx:64-148` · function · ×4 files · ×4 uses

```tsx
export function PopoverSelector<T>({
  triggerLabel, triggerContent, triggerClassName, label, categories, itemKey, isSelected, renderItem, onSelect,
  onReorderCategories, footer, headerAction, view, emptyText = "Nothing to select", placement = "above", panelClassName, onClose,
}: PopoverSelectorProps<T>)
```
