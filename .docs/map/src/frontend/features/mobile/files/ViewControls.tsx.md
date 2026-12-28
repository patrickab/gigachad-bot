# `src/frontend/features/mobile/files/ViewControls.tsx`

Floating touch buttons, such as zoom and fit, for the phone's file views.

Provides:
- Buttons of 44 px, the phone UI's minimum touch target, as an alternative to pinch gestures

Facts:
- The bar is absolutely placed, so the view around it must be positioned

## Directory

- [`src/frontend/features/mobile/files/`](../files.md)

## Imported by

- [`src/frontend/features/mobile/files/ArchitectureFileView.tsx`](ArchitectureFileView.tsx.md)
- [`src/frontend/features/mobile/files/PdfFileView.tsx`](PdfFileView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ViewControlButton`](#interface-ViewControlButton) | function | ×2 | ×10 |  | `src/frontend/features/mobile/files/ViewControls.tsx:14-31` |
| [`ViewControls`](#interface-ViewControls) | function | ×2 | ×4 |  | `src/frontend/features/mobile/files/ViewControls.tsx:6-12` |

<a id="interface-ViewControlButton"></a>

**`ViewControlButton`** · `src/frontend/features/mobile/files/ViewControls.tsx:14-31` · function · ×2 files · ×10 uses

```tsx
export function ViewControlButton({ label, onClick, disabled = false, children }: {
  label: string
  onClick: () => void
  disabled?: boolean
  children: ReactNode
})
```

<a id="interface-ViewControls"></a>

**`ViewControls`** · `src/frontend/features/mobile/files/ViewControls.tsx:6-12` · function · ×2 files · ×4 uses

```tsx
export function ViewControls({ children }: { children: ReactNode })
```
