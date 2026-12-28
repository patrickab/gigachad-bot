# `src/frontend/components/ui/Dialog.tsx`

A yes/no question in a small dialog window, asked before a destructive action.

Consumes:
- The floating window in its dialog variant, which draws backdrop, card and header

Provides:
- Enter confirms unless Cancel has the focus; Escape and the backdrop cancel; the owner holds the open state

Facts:
- It is drawn in the body and stops mouse presses at its wrapper, so the menu or picker that opened it stays open
- The confirm button takes the focus when the dialog opens

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](FloatingWindow.tsx.md)

## Imported by

- [`src/frontend/features/conversation/TurnQuestion.tsx`](../../features/conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](../../features/pi/useUnmergedConfirmation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConfirmDialog`](#interface-ConfirmDialog) | function | ×2 | ×2 | A yes/no question in a dialog window: Enter confirms (unless on Cancel), Escape and the backdrop cancel. | `src/frontend/components/ui/Dialog.tsx:15-46` |

<a id="interface-ConfirmDialog"></a>

**`ConfirmDialog`** · `src/frontend/components/ui/Dialog.tsx:15-46` · function · ×2 files · ×2 uses

```tsx
export function ConfirmDialog({ open, icon, title, body, confirmLabel, onConfirm, onCancel }: {
  open: boolean
  icon: LucideIcon
  title: string
  body: string
  confirmLabel: string
  onConfirm: () => void
  onCancel: () => void
})
```

A yes/no question in a dialog window: Enter confirms (unless on Cancel), Escape and the backdrop cancel.

- A press on it counts as inside for the menu or picker that asked, which stays open
