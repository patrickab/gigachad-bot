# `src/frontend/components/ui/PopoverSelector.tsx`

A dropdown to pick one item from a list, with optional category tabs, footer and a settings view.

Used for choices such as the model, where items fall into categories and a settings screen can take the list's place inside the same panel.

Consumes:
- The pill popover for the trigger, panel and closing

Provides:
- Opens on the category holding the current choice and scrolls it into view
- Category tabs the user can reorder by dragging, reported to the owner, who keeps the order
- Picking an item reports it and closes the panel

State:
- The category chosen by hand, forgotten on every close

Facts:
- While a settings view is set it replaces tabs, list and footer, and arrow keys no longer move through items
- The segmented switch shows only together with a settings view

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
| [`PopoverSelector`](#interface-PopoverSelector) | function | ×4 | ×4 | Pill trigger opening a list to pick one item from. The up and down arrows move through the items, Enter or Space picks,… | `src/frontend/components/ui/PopoverSelector.tsx:56-147` |
| [`SelectorSwitch`](#interface-SelectorSwitch) | interface | ×0 | ×0 | A segmented choice above a selector's `view`: `value` is the shown option's id. | `src/frontend/components/ui/PopoverSelector.tsx:16-21` |

<a id="interface-PopoverSelector"></a>

**`PopoverSelector`** · `src/frontend/components/ui/PopoverSelector.tsx:56-147` · function · ×4 files · ×4 uses

```tsx
export function PopoverSelector<T>({
  triggerLabel, triggerContent, triggerClassName, label, categories, itemKey, isSelected, renderItem, onSelect,
  onReorderCategories, footer, switcher, headerAction, view, emptyText = "Nothing to select", placement = "above", panelClassName, onClose,
}: PopoverSelectorProps<T>)
```

Pill trigger opening a list to pick one item from. The up and down arrows move through the items, Enter or Space picks, Escape closes.

<a id="interface-SelectorSwitch"></a>

**`SelectorSwitch`** · `src/frontend/components/ui/PopoverSelector.tsx:16-21` · interface · ×0 files · ×0 uses

```tsx
export interface SelectorSwitch
```

A segmented choice above a selector's `view`: `value` is the shown option's id.
