# `src/frontend/features/zettelkasten/NoteGraph.tsx`

The notes as a graph: a dot per note, larger the longer its text, and a line per link. React draws the resting picture;…

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/features/zettelkasten/noteLinks.ts`](noteLinks.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NoteGraph`](#interface-NoteGraph) | function | ×1 | ×1 |  | `src/frontend/features/zettelkasten/NoteGraph.tsx:100-159` |

<a id="interface-NoteGraph"></a>

**`NoteGraph`** · `src/frontend/features/zettelkasten/NoteGraph.tsx:100-159` · function · ×1 files · ×1 uses

```tsx
export function NoteGraph({ notes, onOpen }: { notes: readonly ZettelkastenEntry[]; onOpen: (name: string, title?: string) => void })
```
