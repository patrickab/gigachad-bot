# `src/frontend/components/ui/SaveAsModal.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](Dialog.tsx.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../../features/editor/canvas/CanvasWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SaveAsModal`](#interface-SaveAsModal) | function | ×2 | ×2 | Modal with one text input; Enter submits the trimmed value. | `src/frontend/components/ui/SaveAsModal.tsx:19-52` |

<a id="interface-SaveAsModal"></a>

**`SaveAsModal`** · `src/frontend/components/ui/SaveAsModal.tsx:19-52` · function · ×2 files · ×2 uses

```tsx
export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save }: SaveAsModalProps)
```

Modal with one text input; Enter submits the trimmed value.
