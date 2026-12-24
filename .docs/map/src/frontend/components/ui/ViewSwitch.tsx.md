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

- [`src/frontend/features/chat/preview/AttachmentPreview.tsx`](../../features/chat/preview/AttachmentPreview.tsx.md)
- [`src/frontend/features/editor/EditorViewSwitch.tsx`](../../features/editor/EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/diff/DiffViewer.tsx`](../../features/editor/diff/DiffViewer.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/pi/FactorySidebar.tsx`](../../features/pi/FactorySidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ViewSwitch`](#interface-ViewSwitch) | function | ×6 | ×7 | A segmented switch: one `aria-pressed` button per option, the one matching `value` styled `activeClass`. | `src/frontend/components/ui/ViewSwitch.tsx:4-29` |

<a id="interface-ViewSwitch"></a>

**`ViewSwitch`** · `src/frontend/components/ui/ViewSwitch.tsx:4-29` · function · ×6 files · ×7 uses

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
