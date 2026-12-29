# `src/frontend/features/zettelkasten/snapZettelkastenView.tsx`

Places the zettelkasten in the app: an overview in the left sidebar, each note as content beside the tab.

Consumes:
- The overview and note page, loaded in the browser only when shown
- The shared view system for sidebar tools and content beside a tab

Provides:
- The zettelkasten sidebar tool, whose `path` is the search
- The note view, whose `path` is the note's name, and a function that opens a note

Facts:
- A pressed tag searches with a regular expression that leaves out longer tags; the tag goes in unescaped

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](Note.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/ZettelkastenEdit.tsx`](../pi/ZettelkastenEdit.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openZettelkastenNote`](#interface-openZettelkastenNote) | function | ×2 | ×2 |  | `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-34` |
| [`noteView`](#interface-noteView) | constant | ×0 | ×0 | `path` is the note's name. | `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:23-30` |
| [`zettelkastenView`](#interface-zettelkastenView) | constant | ×0 | ×0 | `path` is the search. | `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:41-49` |

<a id="interface-openZettelkastenNote"></a>

**`openZettelkastenNote`** · `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-34` · function · ×2 files · ×2 uses

```tsx
export function openZettelkastenNote(name: string, title?: string)
```

<a id="interface-noteView"></a>

**`noteView`** · `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:23-30` · constant · ×0 files · ×0 uses

```tsx
export const noteView
```

`path` is the note's name.

<a id="interface-zettelkastenView"></a>

**`zettelkastenView`** · `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:41-49` · constant · ×0 files · ×0 uses

```tsx
export const zettelkastenView
```

`path` is the search.
