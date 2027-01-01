# `src/frontend/features/editor/canvas/CanvasToolMenu.tsx`

The tools a pen with its buttons does not need, behind one menu, and the button that puts the chosen one away.

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureMenu.tsx`](../architecture/ArchitectureMenu.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/ink/canvasInk.ts`](ink/canvasInk.ts.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](selection/useRubberBand.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasToolbar.tsx`](CanvasToolbar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolChoice`](#interface-ToolChoice) | type | ×2 | ×4 | A tool chosen by hand: of the ink, of the rubber band or of the diagram. | `src/frontend/features/editor/canvas/CanvasToolMenu.tsx:12` |
| [`ActiveToolButton`](#interface-ActiveToolButton) | function | ×1 | ×1 | Shows nothing while no tool of the menu is chosen. | `src/frontend/features/editor/canvas/CanvasToolMenu.tsx:28-32` |
| [`CanvasToolMenu`](#interface-CanvasToolMenu) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolMenu.tsx:34-66` |

<a id="interface-ToolChoice"></a>

**`ToolChoice`** · `src/frontend/features/editor/canvas/CanvasToolMenu.tsx:12` · type · ×2 files · ×4 uses

```tsx
export type ToolChoice
```

A tool chosen by hand: of the ink, of the rubber band or of the diagram.

<a id="interface-ActiveToolButton"></a>

**`ActiveToolButton`** · `src/frontend/features/editor/canvas/CanvasToolMenu.tsx:28-32` · function · ×1 files · ×1 uses

```tsx
export function ActiveToolButton({ tool, onPick }: { tool: ToolChoice | null; onPick: (tool: ToolChoice | null) => void })
```

Shows nothing while no tool of the menu is chosen.

<a id="interface-CanvasToolMenu"></a>

**`CanvasToolMenu`** · `src/frontend/features/editor/canvas/CanvasToolMenu.tsx:34-66` · function · ×1 files · ×1 uses

```tsx
export function CanvasToolMenu({ tool, onPick, onFit }: {
  tool: ToolChoice | null
  onPick: (tool: ToolChoice | null) => void
  onFit: () => void
})
```
