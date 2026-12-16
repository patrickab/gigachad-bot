# `src/frontend/features/editor/canvas/FileCanvasEditor.tsx`

?

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../../contexts/ProjectContext.tsx.md)
- [`src/frontend/features/editor/EditorShell.tsx`](../EditorShell.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/hooks/useDebouncedSave.ts`](../../../hooks/useDebouncedSave.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../../hooks/useModeLabel.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](../../../lib/domain/canvasDocument.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileCanvasEditor`](#interface-FileCanvasEditor) | function | ×0 | ×0 | Full-screen overlay for a file-root canvas: loads through the file viewer, autosaves to the same file. | `src/frontend/features/editor/canvas/FileCanvasEditor.tsx:33-62` |

<a id="interface-FileCanvasEditor"></a>

**`FileCanvasEditor`** · `src/frontend/features/editor/canvas/FileCanvasEditor.tsx:33-62` · function · ×0 files · ×0 uses

```tsx
export function FileCanvasEditor({ path, slug, onClose, onModeLabel }: FileCanvasEditorProps)
```

Full-screen overlay for a file-root canvas: loads through the file viewer, autosaves to the same file.
