# `src/frontend/features/editor/EditorShell.tsx`

Frame of a document editor: an overlay that fills the pane, with a paper or transparent background.

Consumes:
- A positioned ancestor: the overlay is absolute and fills it

Provides:
- A full-pane flex column for an editor's content, above the pane behind it

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imported by

- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](canvas/FileCanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorShell`](#interface-EditorShell) | function | ×2 | ×4 | `transparent` shows the app background, for a surface of framed pages. | `src/frontend/features/editor/EditorShell.tsx:6-19` |

<a id="interface-EditorShell"></a>

**`EditorShell`** · `src/frontend/features/editor/EditorShell.tsx:6-19` · function · ×2 files · ×4 uses

```tsx
export function EditorShell({ children, transparent = false }: { children: ReactNode; transparent?: boolean })
```

`transparent` shows the app background, for a surface of framed pages.
