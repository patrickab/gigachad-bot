# `src/frontend/features/zettelkasten/MoveMenu.tsx`

The menu that moves a zettelkasten note into another folder.

Consumes:
- The zettelkasten library's folders and its move action

Provides:
- The move button and menu, used on a note's card and page
- The shown name of a folder: the empty name is `Unsorted`

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/components/ui/MenuPopover.tsx`](../../components/ui/MenuPopover.tsx.md)
- [`src/frontend/features/zettelkasten/useZettelkasten.ts`](useZettelkasten.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/zettelkasten/Note.tsx`](Note.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MoveMenu`](#interface-MoveMenu) | function | ×2 | ×2 |  | `src/frontend/features/zettelkasten/MoveMenu.tsx:11-36` |
| [`folderLabel`](#interface-folderLabel) | constant | ×2 | ×2 |  | `src/frontend/features/zettelkasten/MoveMenu.tsx:9` |

<a id="interface-MoveMenu"></a>

**`MoveMenu`** · `src/frontend/features/zettelkasten/MoveMenu.tsx:11-36` · function · ×2 files · ×2 uses

```tsx
export function MoveMenu({ entry, library }: { entry: ZettelkastenEntry; library: ZettelkastenLibrary })
```

<a id="interface-folderLabel"></a>

**`folderLabel`** · `src/frontend/features/zettelkasten/MoveMenu.tsx:9` · constant · ×2 files · ×2 uses

```tsx
export const folderLabel
```
