# `src/frontend/components/ui/Dialog.tsx`

A yes/no question in a small dialog window, asked before a destructive action.

Consumes:
- The floating window in its dialog variant, which draws backdrop, card and header

Provides:
- Enter confirms unless Cancel has the focus; Escape and the backdrop cancel; the owner holds the open state
- `topLayer` lays it above every z-index, for a question asked from a view that covers the app

Facts:
- It is drawn in the body and stops mouse presses at its wrapper, so the menu or picker that opened it stays open
- The confirm button takes the focus when the dialog opens
- It renders nothing before hydration

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/FloatingWindow.tsx`](FloatingWindow.tsx.md)
- [`src/frontend/components/ui/controlClasses.ts`](controlClasses.ts.md)
- [`src/frontend/hooks/useIsHydrated.ts`](../../hooks/useIsHydrated.ts.md)

## Imported by

- [`src/frontend/features/conversation/TurnQuestion.tsx`](../../features/conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormRecords.tsx`](../../features/factory/panel/BrainstormRecords.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](../../features/pi/useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/threads/PreviewBody.tsx`](../../features/threads/PreviewBody.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ConfirmDialog`](#interface-ConfirmDialog) | function | ×4 | ×5 |  | `src/frontend/components/ui/Dialog.tsx:12-46` |

<a id="interface-ConfirmDialog"></a>

**`ConfirmDialog`** · `src/frontend/components/ui/Dialog.tsx:12-46` · function · ×4 files · ×5 uses

```tsx
export function ConfirmDialog({ open, icon, title, body, confirmLabel, topLayer, onConfirm, onCancel }: {
  open: boolean
  icon: LucideIcon
  title: string
  body: string
  confirmLabel: string
  /** Lies above every z-index, for a question asked from a view that covers the app. */
  topLayer?: boolean
  onConfirm: () => void
  onCancel: () => void
})
```
