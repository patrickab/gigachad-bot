# `src/frontend/features/editor/canvas/CanvasToolbar.tsx`

The desktop canvas toolbar: add menu, ink tools, lasso and screenshot selection, undo, redo and zoom.

The canvas editor renders it. It only arranges controls and reports the user's choices: the ink settings, pointer tool and history are owned by its caller.

Consumes:
- The ink settings and the pointer tool, held by the canvas editor
- The top bar's drawing and view slots, when the surrounding tab offers both

Provides:
- Drawing controls with a hint for the erasing, lasso and selection states, and view controls with capture, undo, redo and zoom

Facts:
- The bar moves into the app's top bar only when both slots exist, otherwise it shows inline above the canvas

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/ToolbarButtons.tsx`](../../../components/ui/ToolbarButtons.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/editor/canvas/camera/liveCamera.ts`](camera/liveCamera.ts.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramTools.tsx`](diagram/DiagramTools.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/ink/InkTools.tsx`](ink/InkTools.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useRubberBand.ts`](selection/useRubberBand.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../../hooks/useStore.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasToolbar`](#interface-CanvasToolbar) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/CanvasToolbar.tsx:40-81` |

<a id="interface-CanvasToolbar"></a>

**`CanvasToolbar`** · `src/frontend/features/editor/canvas/CanvasToolbar.tsx:40-81` · function · ×1 files · ×1 uses

```tsx
export function CanvasToolbar({
  addMenu, ink, tool, onToggleTool, diagramTool, onPickDiagramTool, isErasing, selectedCount,
  onUndo, onRedo, canUndo, canRedo, camera, hostScale, onFit,
}: CanvasToolbarProps)
```
