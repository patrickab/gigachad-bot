# `src/frontend/components/ui/ViewSwitch.tsx`

Segmented switch between a few views or modes, one pressed button per option.

Provides:
- Works for text and for boolean values; every part's look can be replaced

Invariants:
- Option labels must be unique: they key the buttons

Facts:
- Class props replace the defaults instead of adding to them

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/preview/AttachmentPreview.tsx`](../../features/conversation/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/EditorViewSwitch.tsx`](../../features/editor/EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/diff/DiffSurface.tsx`](../../features/editor/diff/DiffSurface.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/navigation/UsageDashboard.tsx`](../../features/navigation/UsageDashboard.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../../features/pi/useThreadFindings.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ViewSwitch`](#interface-ViewSwitch) | function | ×8 | ×12 | A segmented switch: one `aria-pressed` button per option, the one matching `value` styled `activeClass`. | `src/frontend/components/ui/ViewSwitch.tsx:10-35` |
| [`ROW_SWITCH_CLASSES`](#interface-ROW_SWITCH_CLASSES) | constant | ×2 | ×3 | The look of a switch at the end of a panel's tab row. | `src/frontend/components/ui/ViewSwitch.tsx:4-7` |

<a id="interface-ViewSwitch"></a>

**`ViewSwitch`** · `src/frontend/components/ui/ViewSwitch.tsx:10-35` · function · ×8 files · ×12 uses

```tsx
export function ViewSwitch<T extends string | boolean>({ label = "Show as", value, onChange, options, className = "flex gap-px rounded-md bg-surface p-0.5", buttonClass = "rounded px-2 py-0.5 text-xs transition-colors", activeClass = "bg-surface-elevated text-ink", inactiveClass = "text-ink-subtle hover:text-ink" }: {
  label?: string
  value: T
  onChange: (value: T) => void
  options: readonly (readonly [T, string])[]
  className?: string
  buttonClass?: string
  activeClass?: string
  inactiveClass?: string
})
```

A segmented switch: one `aria-pressed` button per option, the one matching `value` styled `activeClass`.

<a id="interface-ROW_SWITCH_CLASSES"></a>

**`ROW_SWITCH_CLASSES`** · `src/frontend/components/ui/ViewSwitch.tsx:4-7` · constant · ×2 files · ×3 uses

```tsx
export const ROW_SWITCH_CLASSES
```

The look of a switch at the end of a panel's tab row.
