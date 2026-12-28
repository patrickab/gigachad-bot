# `src/frontend/features/editor/canvas/CompanionCanvas.tsx`

A stored canvas in a window or side panel beside the tab's surface.

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/top-bar/TopBar.tsx`](../../../components/ui/top-bar/TopBar.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CompanionCanvas`](#interface-CompanionCanvas) | constant | ×0 | ×0 | Its host puts it in a `KeyScope`. Its tools float over the drawing and shrink with it. | `src/frontend/features/editor/canvas/CompanionCanvas.tsx:37-53` |
| [`companionScale`](#interface-companionScale) | function | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CompanionCanvas.tsx:17-19` |

<a id="interface-CompanionCanvas"></a>

**`CompanionCanvas`** · `src/frontend/features/editor/canvas/CompanionCanvas.tsx:37-53` · constant · ×0 files · ×0 uses

```tsx
export const CompanionCanvas
```

Its host puts it in a `KeyScope`. Its tools float over the drawing and shrink with it.

<a id="interface-companionScale"></a>

**`companionScale`** · `src/frontend/features/editor/canvas/CompanionCanvas.tsx:17-19` · function · ×0 files · ×0 uses

```tsx
export function companionScale(width: number): number
```
