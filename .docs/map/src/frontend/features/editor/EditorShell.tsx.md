# `src/frontend/features/editor/EditorShell.tsx`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imported by

- [`src/frontend/features/editor/TextDocumentEditor.tsx`](TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/FileCanvasEditor.tsx`](canvas/FileCanvasEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorShell`](#interface-EditorShell) | function | ×2 | ×4 | Frame of a document editor: a full-pane overlay on `bg-paper`, or with `transparent` on the app background, for a… | `src/frontend/features/editor/EditorShell.tsx:5-18` |

<a id="interface-EditorShell"></a>

**`EditorShell`** · `src/frontend/features/editor/EditorShell.tsx:5-18` · function · ×2 files · ×4 uses

```tsx
export function EditorShell({ children, transparent = false }: { children: ReactNode; transparent?: boolean })
```

Frame of a document editor: a full-pane overlay on `bg-paper`, or with `transparent` on the app background, for a surface of framed pages.
