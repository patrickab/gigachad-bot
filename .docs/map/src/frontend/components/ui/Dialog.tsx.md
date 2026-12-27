# `src/frontend/components/ui/Dialog.tsx`

The shell of small centered dialogs: dimmed backdrop, animated card and an icon-and-title header.

Consumes:
- The shared backdrop, which centers it on the content area
- The app's stack of Escape handlers, joined only while open

Provides:
- Closing by Escape or a backdrop click, both reported to the owner, who holds the open state

Facts:
- Initial focus waits 50 ms, because the field mounts with the enter animation
- The card does not clip its content, so a select's list may reach past its edge
- The card has no dialog role or accessible name of its own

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
