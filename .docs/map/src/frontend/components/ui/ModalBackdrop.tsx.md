# `src/frontend/components/ui/ModalBackdrop.tsx`

?

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/ContentArea.tsx`](ContentArea.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](Dialog.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](FloatingWindow.tsx.md)
- [`src/frontend/features/chat/composer/DrawingCanvas.tsx`](../../features/chat/composer/DrawingCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModalBackdrop`](#interface-ModalBackdrop) | function | ×4 | ×8 | Full-screen fading overlay that centers its children over the content area and calls `onClose` when the backdrop itself… | `src/frontend/components/ui/ModalBackdrop.tsx:9-28` |

<a id="interface-ModalBackdrop"></a>

**`ModalBackdrop`** · `src/frontend/components/ui/ModalBackdrop.tsx:9-28` · function · ×4 files · ×8 uses

```tsx
export function ModalBackdrop({ onClose, className, children }: { onClose?: () => void; className?: string; children?: ReactNode })
```

Full-screen fading overlay that centers its children over the content area and calls `onClose` when the backdrop itself is clicked. Fades instantly under reduced motion.
