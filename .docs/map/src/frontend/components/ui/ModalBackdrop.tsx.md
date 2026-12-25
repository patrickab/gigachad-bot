# `src/frontend/components/ui/ModalBackdrop.tsx`

The dimmed full-screen layer behind dialogs and floating windows, centering them over the main content.

Consumes:
- The insets of the visible content area, so sidebars do not push the overlay off-center

Provides:
- A click anywhere on it asks the owner to close when the owner gave a close handler; stacking order comes from the caller's class

Invariants:
- Content that must survive a click has to stop the click's propagation: the backdrop does not check the target

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/ContentArea.tsx`](ContentArea.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](Dialog.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](FloatingWindow.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../../features/conversation/composer/DrawingCanvas.tsx.md)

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
