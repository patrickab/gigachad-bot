# `src/frontend/components/ui/SaveAsModal.tsx`

Small dialog asking for one name, e.g. to save a chat; Enter submits.

Consumes:
- The shared dialog shell
- The reason of a failed save from the owner, shown below the name

Provides:
- The trimmed name; blank names are ignored

State:
- The typed name, emptied on each opening

Facts:
- Saving does not close the dialog, the owner does; there is no submit button, only Enter

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](Dialog.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](ErrorText.tsx.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../app/_components/TabContent.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](../../features/editor/canvas/CanvasWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SaveAsModal`](#interface-SaveAsModal) | function | ×2 | ×2 | Modal with one text input; Enter submits the trimmed value. | `src/frontend/components/ui/SaveAsModal.tsx:23-57` |

<a id="interface-SaveAsModal"></a>

**`SaveAsModal`** · `src/frontend/components/ui/SaveAsModal.tsx:23-57` · function · ×2 files · ×2 uses

```tsx
export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save, error }: SaveAsModalProps)
```

Modal with one text input; Enter submits the trimmed value.
