# `src/frontend/features/zettelkasten/Note.tsx`

One note of the zettelkasten to read or edit, with its tags and the notes that link to it.

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/Library.tsx`](../../components/ui/Library.tsx.md)
- [`src/frontend/features/zettelkasten/MoveMenu.tsx`](MoveMenu.tsx.md)
- [`src/frontend/features/zettelkasten/NoteEditor.tsx`](NoteEditor.tsx.md)
- [`src/frontend/features/zettelkasten/noteLinks.ts`](noteLinks.ts.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](useZettelkasten.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](snapZettelkastenView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Note`](#interface-Note) | function | ×0 | ×0 |  | `src/frontend/features/zettelkasten/Note.tsx:25-92` |

<a id="interface-Note"></a>

**`Note`** · `src/frontend/features/zettelkasten/Note.tsx:25-92` · function · ×0 files · ×0 uses

```tsx
export function Note({ name, isShown, onOpen, onOpenTag, onDeleted }: { name: string; isShown: boolean; onOpen: (name: string) => void; onOpenTag: (tag: string) => void; onDeleted: () => void })
```
