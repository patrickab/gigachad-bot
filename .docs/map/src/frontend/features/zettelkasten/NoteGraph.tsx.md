# `src/frontend/features/zettelkasten/NoteGraph.tsx`

Draws the zettelkasten notes and their links as a graph that can be zoomed, dragged and clicked.

Each note is a dot, larger the longer its text. React draws the resting picture; while something moves, positions are written straight into the SVG.

Consumes:
- The note entries and their link pairs
- d3's force, drag and zoom libraries

Provides:
- The graph view, which reports a pressed note

Invariants:
- The drag code matches drawn lines to link pairs by their order

Facts:
- The layout is computed anew only when the set of notes or links changes, so the periodic re-reading of notes does not move it
- Dragged positions live in the DOM and the running simulation, and are not stored

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/features/zettelkasten/noteLinks.ts`](noteLinks.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](../../hooks/useWheelGestures.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteGraph`](#interface-NoteGraph) | function | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteGraph.tsx:101-175` |

<a id="interface-NoteGraph"></a>

**`NoteGraph`** · `src/frontend/features/zettelkasten/NoteGraph.tsx:101-175` · function · ×1 files · ×1 uses

```tsx
export function NoteGraph({ notes, onOpen }: { notes: readonly ZettelkastenEntry[]; onOpen: (name: string, title?: string) => void })
```
