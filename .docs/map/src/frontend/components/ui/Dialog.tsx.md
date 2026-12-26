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

- [`src/frontend/components/ui/ModalBackdrop.tsx`](ModalBackdrop.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/components/ui/SaveAsModal.tsx`](SaveAsModal.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../../features/conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/editor/architecture/RemoveReferenceDialog.tsx`](../../features/editor/architecture/RemoveReferenceDialog.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/pi/findings/FindingActions.tsx`](../../features/pi/findings/FindingActions.tsx.md)
- [`src/frontend/features/pi/useUnmergedConfirmation.tsx`](../../features/pi/useUnmergedConfirmation.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)
- [`src/frontend/features/sign-in/SignInDialog.tsx`](../../features/sign-in/SignInDialog.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Dialog`](#interface-Dialog) | function | ×8 | ×16 | Centered modal shell: backdrop, animated card with icon + title header, Escape and backdrop-click close. The card fades… | `src/frontend/components/ui/Dialog.tsx:28-63` |
| [`ConfirmDialog`](#interface-ConfirmDialog) | function | ×2 | ×2 | A yes/no question in a `Dialog`: Enter confirms (unless on Cancel), Escape and the backdrop cancel. | `src/frontend/components/ui/Dialog.tsx:71-103` |

<a id="interface-Dialog"></a>

**`Dialog`** · `src/frontend/components/ui/Dialog.tsx:28-63` · function · ×8 files · ×16 uses

```tsx
export function Dialog({ open, onClose, icon: Icon, title, initialFocusRef, panelClassName = DEFAULT_PANEL_CLASS, widthClassName = "max-w-sm", children }: DialogProps)
```

Centered modal shell: backdrop, animated card with icon + title header, Escape and backdrop-click close. The card fades and grows in, instantly under reduced motion.

<a id="interface-ConfirmDialog"></a>

**`ConfirmDialog`** · `src/frontend/components/ui/Dialog.tsx:71-103` · function · ×2 files · ×2 uses

```tsx
export function ConfirmDialog({ open, icon, title, body, confirmLabel, onConfirm, onCancel }: {
  open: boolean
  icon: ElementType
  title: string
  body: string
  confirmLabel: string
  onConfirm: () => void
  onCancel: () => void
})
```

A yes/no question in a `Dialog`: Enter confirms (unless on Cancel), Escape and the backdrop cancel.

- In a portal: a `backdrop-filter` around the caller would hold a fixed overlay inside its box
- A press on it counts as inside for the menu or picker that asked, which stays open
