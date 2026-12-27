# `src/frontend/features/zettelkasten/Zettelkasten.tsx`

The zettelkasten window: notes by folder or as a link graph, a search, and reading or editing one note.

Consumes:
- The note library of `useZettelkasten`

Provides:
- The view for a given note or for the folders alone

Facts:
- The search field is debounced by 200 ms and takes regular expressions; a tag click searches for exactly that tag
- Opening a note marks it as read

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/features/zettelkasten/MoveMenu.tsx`](MoveMenu.tsx.md)
- [`src/frontend/features/zettelkasten/NoteGraph.tsx`](NoteGraph.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](useZettelkasten.ts.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Zettelkasten`](#interface-Zettelkasten) | function | ×0 | ×0 | The folders with the notes that match `query`; `onOpen` shows a note, `shownNote` is the one on screen. | `src/frontend/features/zettelkasten/Zettelkasten.tsx:23-62` |

<a id="interface-Zettelkasten"></a>

**`Zettelkasten`** · `src/frontend/features/zettelkasten/Zettelkasten.tsx:23-62` · function · ×0 files · ×0 uses

```tsx
export function Zettelkasten({ isShown, query, onQuery, shownNote, onOpen }: {
  isShown: boolean
  query: string
  onQuery: (query: string) => void
  shownNote: string | null
  onOpen: (name: string, title?: string) => void
})
```

The folders with the notes that match `query`; `onOpen` shows a note, `shownNote` is the one on screen.
