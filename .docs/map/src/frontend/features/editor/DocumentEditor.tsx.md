# `src/frontend/features/editor/DocumentEditor.tsx`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/RawFileView.tsx`](RawFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](canvas/LazyCanvas.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/LazyDocumentEditor.ts`](LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](canvas/CanvasWorkspace.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentEditor`](#interface-DocumentEditor) | function | ×1 | ×1 | Route a document path to its viewer or editor: image, architecture source, canvas (file-root or collaborative), or… | `src/frontend/features/editor/DocumentEditor.tsx:17-23` |

<a id="interface-DocumentEditor"></a>

**`DocumentEditor`** · `src/frontend/features/editor/DocumentEditor.tsx:17-23` · function · ×1 files · ×1 uses

```tsx
export function DocumentEditor(props: DocumentEditorProps)
```

Route a document path to its viewer or editor: image, architecture source, canvas (file-root or collaborative), or text. Notebooks open in the tab's `NotebookWorkbench`.
