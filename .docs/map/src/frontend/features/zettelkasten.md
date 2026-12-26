# `src/frontend/features/zettelkasten`

?

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`NoteEditor.tsx`](zettelkasten/NoteEditor.tsx.md)                     | A note's whole file as text, its YAML header included, saved by the button or Ctrl/Cmd+S. |
| [`NoteGraph.tsx`](zettelkasten/NoteGraph.tsx.md)                       | The notes as a graph: a dot per note, larger the longer its text, and a line per link. |
| [`Zettelkasten.tsx`](zettelkasten/Zettelkasten.tsx.md)                 | The user's zettelkasten: every folder with its notes and a search, or one note to read or edit (`NoteEditor`) beside… |
| [`noteLinks.ts`](zettelkasten/noteLinks.ts.md)                         | `[[name]]` and `[[name\|text]]` links between notes: as Markdown links the renderer draws, and which notes they connect. |
| [`snapZettelkastenView.tsx`](zettelkasten/snapZettelkastenView.tsx.md) | The zettelkasten as a view that floats and snaps: one view for all notes, whose `path` is the open note's name, "" for… |
| [`useZettelkasten.ts`](zettelkasten/useZettelkasten.ts.md)             | The zettelkasten's notes and folders as the window shows them, and the changes the user makes to them. |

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
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/pi/`](pi.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openZettelkasten`](zettelkasten/snapZettelkastenView.tsx.md#interface-openZettelkasten) | function | ×2 | ×2 | Show the zettelkasten on top, at `note` or where it was left. | `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-37` |

**`openZettelkasten`** · `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-37` · function · ×2 files · ×2 uses

```tsx
export function openZettelkasten(note?: string)
```

Show the zettelkasten on top, at `note` or where it was left.
