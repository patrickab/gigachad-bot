# `src/frontend/components/ui/StyledSelect.tsx`

The app's own dropdown select, as a boxed form field or as plain inline text.

Consumes:
- The app's stack of Escape handlers, joined while the list is open and the select is not disabled

Provides:
- Keyboard choice from the trigger: arrows open the list, then change the value; Home and End pick the ends directly
- Escape closes an open list wherever the focus is, except in a terminal, and reaches nothing around it, such as the dialog holding the select

State:
- Whether the list is open, local

Facts:
- Every pick closes the list, arrow keys included: a second arrow press opens it again
- Escape does not move the focus: with an option focused, closing the list removes the focused element
- The list is placed in the trigger's box, not in a portal, so a clipping ancestor cuts it off
- The class prop styles only the inline variant and is ignored for the box

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useOutsidePress.ts`](../../hooks/useOutsidePress.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](file-tree/FileTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureNodeCard.tsx`](../../features/editor/architecture/ArchitectureNodeCard.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](../../features/pi/WaveAnalytics.tsx.md)
- [`src/frontend/features/settings/ModelSettingsPanel.tsx`](../../features/settings/ModelSettingsPanel.tsx.md)
- [`src/frontend/features/settings/PiPackageGallery.tsx`](../../features/settings/PiPackageGallery.tsx.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StyledSelect`](#interface-StyledSelect) | function | ×10 | ×17 | Custom listbox with arrow, Home, and End key navigation. Arrows change the value directly, so the list need not be open. | `src/frontend/components/ui/StyledSelect.tsx:23-69` |

<a id="interface-StyledSelect"></a>

**`StyledSelect`** · `src/frontend/components/ui/StyledSelect.tsx:23-69` · function · ×10 files · ×17 uses

```tsx
export function StyledSelect({ options, value, onChange, ariaLabel = "Select option", variant = "box", className, disabled = false, quiet = false }: StyledSelectProps)
```

Custom listbox with arrow, Home, and End key navigation. Arrows change the value directly, so the list need not be open.
