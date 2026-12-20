# `src/frontend/features/editor/canvas/CanvasWorkspace.tsx`

The canvas mode of a tab: the scratch canvas persisted from the last session, or the selected canvas document.

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/SaveAsModal.tsx`](../../../components/ui/SaveAsModal.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/DocumentEditor.tsx`](../DocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../../hooks/useModeLabel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](useCanvasView.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CanvasSelection`](#interface-CanvasSelection) | interface | ×1 | ×3 | A canvas selection carries its owning scope: "" = chat_histories/_notes, otherwise a project slug. | `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:17-20` |
| [`CanvasWorkspace`](#interface-CanvasWorkspace) | function | ×0 | ×0 |  | `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:43-108` |

<a id="interface-CanvasSelection"></a>

**`CanvasSelection`** · `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:17-20` · interface · ×1 files · ×3 uses

```tsx
export interface CanvasSelection
```

A canvas selection carries its owning scope: "" = chat_histories/_notes, otherwise a project slug.

<a id="interface-CanvasWorkspace"></a>

**`CanvasWorkspace`** · `src/frontend/features/editor/canvas/CanvasWorkspace.tsx:43-108` · function · ×0 files · ×0 uses

```tsx
export function CanvasWorkspace({ selected, slug, onCloseEditor, onCreated, onModeLabel, editorModel }: CanvasWorkspaceProps)
```
