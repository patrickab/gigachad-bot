# `src/frontend/features/editor/DocumentEditor.tsx`

Picks the right viewer or editor for a document by its path: image, PDF, architecture source, canvas or text.

Decides how a document opened in the document editor shows, and keeps the editor of a text or disk canvas alive while its file is renamed. A notebook shows as text here; its own view and the workbench of a tab are surfaces of their own.

Consumes:
- Path conventions: the file kind of a path, and whether it is a file on disk
- The rename tracking of editor paths, which tells a renamed file from another one

Provides:
- One set of props for every document type, so callers need not know which editor opens
- PDFs open in the viewer that annotates them
- A rename or move made on this device keeps the text, architecture or disk canvas editor mounted

Invariants:
- A canvas on disk goes to the file-based canvas editor: the collaborative store only serves stored keys
- The text, architecture and disk canvas editors are keyed by a per-file counter, not by path: another file gets a fresh editor, as each holds state of its one file such as a save error or an edit not yet written

Facts:
- Images are read-only here and get only the path and the close handler
- The PDF viewer is keyed by path, so a renamed PDF mounts a new viewer

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/features/editor/RawFileView.tsx`](RawFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](canvas/LazyCanvas.ts.md)
- [`src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts`](pdf/LazyAnnotatedPdfViewer.ts.md)
- [`src/frontend/hooks/useEditorPath.ts`](../../hooks/useEditorPath.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/editor/LazyDocumentEditor.ts`](LazyDocumentEditor.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentEditor`](#interface-DocumentEditor) | function | ×0 | ×0 | Show the document at `path` in its viewer or editor. A notebook shows as text here, its own view is `NotebookWorkbench`. | `src/frontend/features/editor/DocumentEditor.tsx:19-30` |

<a id="interface-DocumentEditor"></a>

**`DocumentEditor`** · `src/frontend/features/editor/DocumentEditor.tsx:19-30` · function · ×0 files · ×0 uses

```tsx
export function DocumentEditor(props: DocumentEditorProps): ReactElement
```

Show the document at `path` in its viewer or editor. A notebook shows as text here, its own view is `NotebookWorkbench`.
