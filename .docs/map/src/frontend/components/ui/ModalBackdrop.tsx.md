# `src/frontend/components/ui/ModalBackdrop.tsx`

The fading, dimmed full-window layer behind dialogs, floating windows and picker previews.

Consumes:
- The reduced-motion preference

Provides:
- A click reaching it asks the owner to close when a close handler is given
- Fades in over 0.18 s and out over 0.12 s, instantly under reduced motion; stacking order comes from the caller's class

Invariants:
- Content that must survive a click has to stop its propagation: the backdrop does not check the target

Facts:
- It blurs what lies behind it; a caller's class can raise the blur, which is then recomputed while anything behind it animates

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/CommandPicker.tsx`](CommandPicker.tsx.md)
- [`src/frontend/components/ui/Dialog.tsx`](Dialog.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](FloatingWindow.tsx.md)
- [`src/frontend/features/conversation/composer/DrawingCanvas.tsx`](../../features/conversation/composer/DrawingCanvas.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModalBackdrop`](#interface-ModalBackdrop) | function | ×4 | ×8 | Full-screen fading overlay that centers its children in the app window and calls `onClose` when the backdrop itself is… | `src/frontend/components/ui/ModalBackdrop.tsx:8-22` |

<a id="interface-ModalBackdrop"></a>

**`ModalBackdrop`** · `src/frontend/components/ui/ModalBackdrop.tsx:8-22` · function · ×4 files · ×8 uses

```tsx
export function ModalBackdrop({ onClose, className, isInstant = false, children }: { onClose?: () => void; className?: string; isInstant?: boolean; children?: ReactNode })
```

Full-screen fading overlay that centers its children in the app window and calls `onClose` when the backdrop itself is clicked. Fades instantly under reduced motion, and in at once when `isInstant`.
