# `src/frontend/components/ui/Dialog.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/ModalBackdrop.tsx`](ModalBackdrop.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/components/ui/SaveAsModal.tsx`](SaveAsModal.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../../features/conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/factory/FactorySettingsDialog.tsx`](../../features/factory/FactorySettingsDialog.tsx.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](../../features/navigation/FileMountPicker.tsx.md)
- [`src/frontend/features/projects/ProjectDashboard.tsx`](../../features/projects/ProjectDashboard.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Dialog`](#interface-Dialog) | function | ×6 | ×12 | Centered modal shell: backdrop, animated card with icon + title header, Escape and backdrop-click close. The card fades… | `src/frontend/components/ui/Dialog.tsx:25-60` |

<a id="interface-Dialog"></a>

**`Dialog`** · `src/frontend/components/ui/Dialog.tsx:25-60` · function · ×6 files · ×12 uses

```tsx
export function Dialog({ open, onClose, icon: Icon, title, initialFocusRef, panelClassName = DEFAULT_PANEL_CLASS, widthClassName = "max-w-sm", children }: DialogProps)
```

Centered modal shell: backdrop, animated card with icon + title header, Escape and backdrop-click close. The card fades and grows in, instantly under reduced motion.
