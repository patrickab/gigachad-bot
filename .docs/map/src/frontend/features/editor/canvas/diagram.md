# `src/frontend/features/editor/canvas/diagram`

?

## Parent

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`DiagramControls.tsx`](diagram/DiagramControls.tsx.md) | What floats over the canvas's diagram: the bar of the selected shape or connection, and the field that edits its text. |
| [`DiagramLayer.tsx`](diagram/DiagramLayer.tsx.md)       | The canvas's shapes and connections, pressed to select, move, resize and connect them. |
| [`DiagramTools.tsx`](diagram/DiagramTools.tsx.md)       | The toolbar's shapes, unfolded on demand, and the switch between hand-drawn and clean diagrams. |
| [`useDiagram.ts`](diagram/useDiagram.ts.md)             | Editing of a canvas's diagram: placing, selecting, moving, resizing, connecting and labelling its shapes. |

## Imports from

- [`src/frontend/components/diagram/`](../../../components/diagram.md)
- [`src/frontend/components/ui/`](../../../components/ui.md)
- [`src/frontend/features/editor/canvas/selection/`](selection.md)
- [`src/frontend/hooks/`](../../../hooks.md)
- [`src/frontend/lib/`](../../../lib.md)
- [`src/frontend/lib/domain/`](../../../lib/domain.md)

## Imported by

- [`src/frontend/features/editor/canvas/`](../canvas.md)
- [`src/frontend/features/editor/canvas/ink/`](ink.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DiagramTool`](diagram/useDiagram.ts.md#interface-DiagramTool) | type | ×2 | ×3 | What the next press on the canvas places. | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:12` |
| [`DiagramControls`](diagram/DiagramControls.tsx.md#interface-DiagramControls) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramControls.tsx:39-98` |
| [`DiagramLayer`](diagram/DiagramLayer.tsx.md#interface-DiagramLayer) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx:32-82` |
| [`DiagramLookSwitch`](diagram/DiagramTools.tsx.md#interface-DiagramLookSwitch) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:46-58` |
| [`DiagramTools`](diagram/DiagramTools.tsx.md#interface-DiagramTools) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:21-42` |
| [`newConnection`](diagram/useDiagram.ts.md#interface-newConnection) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:38-40` |
| [`newShape`](diagram/useDiagram.ts.md#interface-newShape) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:29-31` |
| [`useDiagram`](diagram/useDiagram.ts.md#interface-useDiagram) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/diagram/useDiagram.ts:69-270` |

**`DiagramTool`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:12` · type · ×2 files · ×3 uses

```ts
export type DiagramTool
```

What the next press on the canvas places.

**`DiagramControls`** · `src/frontend/features/editor/canvas/diagram/DiagramControls.tsx:39-98` · function · ×1 files · ×1 uses

```tsx
export function DiagramControls({ shapes, connections, lines, look, measure, scale, offset, diagram }: DiagramControlsProps)
```

**`DiagramLayer`** · `src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx:32-82` · function · ×1 files · ×1 uses

```tsx
export function DiagramLayer({ shapes, connections, lines, look, measure, scale, diagram, isInteractive, spaceDown }: DiagramLayerProps)
```

**`DiagramLookSwitch`** · `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:46-58` · function · ×1 files · ×1 uses

```tsx
export function DiagramLookSwitch({ look, onChange }: { look: DiagramLook; onChange: (look: DiagramLook) => void })
```

**`DiagramTools`** · `src/frontend/features/editor/canvas/diagram/DiagramTools.tsx:21-42` · function · ×1 files · ×1 uses

```tsx
export function DiagramTools({ tool, onPick }: { tool: DiagramTool | null; onPick: (tool: DiagramTool | null) => void })
```

**`newConnection`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function newConnection(from: string, to: string, color: DiagramColor): CanvasConnection
```

**`newShape`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function newShape(kind: ShapeKind, box: Pick<CanvasShape, "x" | "y" | "width" | "height">, color: DiagramColor): CanvasShape
```

**`useDiagram`** · `src/frontend/features/editor/canvas/diagram/useDiagram.ts:69-270` · function · ×1 files · ×1 uses

```ts
export function useDiagram({ liveRef, containerRef, screenToCanvas, beginDrag, commit, applyChange, snapshotOnce, snapshotUnlessOpen, endGesture, addText, isOwnTarget }: DiagramOptions)
```
