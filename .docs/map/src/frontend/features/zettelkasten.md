# `src/frontend/features/zettelkasten`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`MoveMenu.tsx`](zettelkasten/MoveMenu.tsx.md)                         | Puts a note into another folder, from its card and from its page. |
| [`Note.tsx`](zettelkasten/Note.tsx.md)                                 | One note of the zettelkasten to read or edit (`NoteEditor`), the content beside the overview. |
| [`NoteEditor.tsx`](zettelkasten/NoteEditor.tsx.md)                     | A note's whole file as text, its YAML header included, saved by the button or Ctrl/Cmd+S. |
| [`NoteGraph.tsx`](zettelkasten/NoteGraph.tsx.md)                       | The notes as a graph: a dot per note, larger the longer its text, and a line per link. |
| [`Zettelkasten.tsx`](zettelkasten/Zettelkasten.tsx.md)                 | The zettelkasten window: notes by folder or as a link graph, a search, and reading or editing one note. |
| [`noteLinks.ts`](zettelkasten/noteLinks.ts.md)                         | Turns `[[name]]` links and note images into Markdown the app can draw, and finds which notes link to which. |
| [`snapZettelkastenView.tsx`](zettelkasten/snapZettelkastenView.tsx.md) | The zettelkasten as an overview in the left sidebar, whose `path` is its search, and each note as content beside the… |
| [`useZettelkasten.ts`](zettelkasten/useZettelkasten.ts.md)             | Loads the zettelkasten's notes, folders and search hits, keeps them fresh and performs the user's changes. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openZettelkastenNote`](zettelkasten/snapZettelkastenView.tsx.md#interface-openZettelkastenNote) | function | ×2 | ×2 |  | `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-34` |

**`openZettelkastenNote`** · `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-34` · function · ×2 files · ×2 uses

```tsx
export function openZettelkastenNote(name: string, title?: string)
```
