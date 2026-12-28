# `src/frontend/features/memory/EditableText.tsx`

Text in the Memory window that becomes an input on click and saves in place.

Consumes:
- The app's Escape layering, so Escape cancels the edit before it closes anything behind it

Provides:
- Reports a commit only for a changed, non-empty value, and the end of editing in every case

Facts:
- Leaving the field saves, it does not cancel; only Escape discards
- Clearing the text does not delete the entry, the edit is dropped

## Directory

- [`src/frontend/features/memory/`](../memory.md)

## Imports

- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/memory/MemoryLibrary.tsx`](MemoryLibrary.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditableText`](#interface-EditableText) | function | ×1 | ×3 | Text that turns into an input on click: Enter saves, Shift+Enter adds a line when `multiline`, Esc cancels. | `src/frontend/features/memory/EditableText.tsx:14-71` |

<a id="interface-EditableText"></a>

**`EditableText`** · `src/frontend/features/memory/EditableText.tsx:14-71` · function · ×1 files · ×3 uses

```tsx
export function EditableText({ value, label, multiline = false, startEditing = false, className, onCommit, onDone }: {
  value: string
  label: string
  multiline?: boolean
  startEditing?: boolean
  className?: string
  onCommit: (next: string, seen: string) => void
  onDone?: () => void
})
```

Text that turns into an input on click: Enter saves, Shift+Enter adds a line when `multiline`, Esc cancels.

- `onCommit` runs only for a changed, non-empty value; `seen` is the value the editing began with, as `value` may change meanwhile
- `onDone` runs whenever editing ends, `startEditing` opens it in edit mode (new entries)
