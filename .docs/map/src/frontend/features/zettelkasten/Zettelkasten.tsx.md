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

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](NoteEditor.tsx.md)
- [`src/frontend/features/zettelkasten/NoteGraph.tsx`](NoteGraph.tsx.md)
- [`src/frontend/features/zettelkasten/noteLinks.ts`](noteLinks.ts.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](useZettelkasten.ts.md)
- [`src/frontend/hooks/useDebouncedValue.ts`](../../hooks/useDebouncedValue.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Zettelkasten`](#interface-Zettelkasten) | function | ×0 | ×0 | The note `note` beside the folders, or the folders alone for null; `onOpen` goes to another note or back to them. | `src/frontend/features/zettelkasten/Zettelkasten.tsx:30-76` |

<a id="interface-Zettelkasten"></a>

**`Zettelkasten`** · `src/frontend/features/zettelkasten/Zettelkasten.tsx:30-76` · function · ×0 files · ×0 uses

```tsx
export function Zettelkasten({ note, onOpen }: { note: string | null; onOpen: (name: string | null) => void })
```

The note `note` beside the folders, or the folders alone for null; `onOpen` goes to another note or back to them.
