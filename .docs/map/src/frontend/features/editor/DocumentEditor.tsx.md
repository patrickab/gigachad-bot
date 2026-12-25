# `src/frontend/features/editor/DocumentEditor.tsx`

Picks the right viewer or editor for a document by its path: image, architecture source, canvas or text.

Decides how a document opened in the document editor shows. PDFs, notebooks on disk, and the Markdown and LaTeX files the tab opens in the workbench do not pass through here: the tab gives them surfaces of their own.

Consumes:
- Path conventions: file kind by extension, architecture paths, and a leading slash meaning a file on disk

Provides:
- One set of props for every document type, so callers need not know which editor opens

Invariants:
- A canvas with an absolute path goes to the file-based canvas editor: the collaborative store only serves stored keys
- The text, architecture and disk canvas editors are keyed by path: one kept across a path change would save its text or drawing into the other file

Facts:
- Images are read-only here and get only the path and the close handler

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
