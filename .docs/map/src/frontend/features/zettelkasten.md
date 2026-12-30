# `src/frontend/features/zettelkasten`

The app's views of the zettelkasten, the user's notes: browse, search, follow links, read and edit them.

The zettelkasten is the user's collection of notes, Markdown files that link to each other with `[[name]]`. The desktop app's shell and the coding-agent tab use this directory to show the notes by folder or as a link graph, with an overview in the left sidebar and each note as content beside the tab. `useZettelkasten.ts` loads notes, folders and search hits through the frontend's data layer and refreshes them by polling while they are shown and the page is visible. `Zettelkasten.tsx` lists or graphs them, `Note.tsx` and `NoteEditor.tsx` read and edit one, and `noteLinks.ts` turns note links and images into Markdown the app can draw and finds backlinks. Changes go back through the same hook: a delete runs only after its undo time, and a folder or note change asked for while another of the same one runs is not made.

## Boundaries

- The rule for what counts as a note link or as code must match genai-host/src/zettelkasten/store.ts; both sides' tests read genai-host/test/noteLinkCases.json (noteLinks.ts)

## Where to change

- How `[[links]]` and note images are recognised and drawn, or what counts as a backlink: `src/frontend/features/zettelkasten/noteLinks.ts`
- How often notes refresh, delete with undo, or changes that run at the same time: `src/frontend/features/zettelkasten/useZettelkasten.ts`
- Where the notes overview and an opened note appear in the workspace: `src/frontend/features/zettelkasten/snapZettelkastenView.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`MoveMenu.tsx`](zettelkasten/MoveMenu.tsx.md)                         | The menu that moves a zettelkasten note into another folder. |
| [`Note.tsx`](zettelkasten/Note.tsx.md)                                 | Shows one zettelkasten note to read, with its tags and backlinks, and switches to editing it. |
| [`NoteEditor.tsx`](zettelkasten/NoteEditor.tsx.md)                     | Edits a zettelkasten note's whole file as text and saves it without silently overwriting other changes. |
| [`NoteGraph.tsx`](zettelkasten/NoteGraph.tsx.md)                       | Draws the zettelkasten notes and their links as a graph that can be zoomed, dragged and clicked. |
| [`Zettelkasten.tsx`](zettelkasten/Zettelkasten.tsx.md)                 | The zettelkasten window: notes by folder or as a link graph, a search, and reading or editing one note. |
| [`noteLinks.ts`](zettelkasten/noteLinks.ts.md)                         | Turns `[[name]]` links and note images into Markdown the app can draw, and finds which notes link to which. |
| [`snapZettelkastenView.tsx`](zettelkasten/snapZettelkastenView.tsx.md) | Places the zettelkasten in the app: an overview in the left sidebar, each note as content beside the tab. |
| [`useZettelkasten.ts`](zettelkasten/useZettelkasten.ts.md)             | Loads the zettelkasten's notes, folders and search hits, keeps them fresh and performs the user's changes. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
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
