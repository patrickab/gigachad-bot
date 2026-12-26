# `src/frontend/features/zettelkasten/snapZettelkastenView.tsx`

The zettelkasten as a view that floats and snaps: one view for all notes, whose `path` is the open note's name, "" for…

## Directory

- [`src/frontend/features/zettelkasten/`](../zettelkasten.md)

## Imports

- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](Zettelkasten.tsx.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../navigation/SidebarBody.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`openZettelkasten`](#interface-openZettelkasten) | function | ×2 | ×2 | Show the zettelkasten on top, at `note` or where it was left. | `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-37` |
| [`zettelkastenView`](#interface-zettelkastenView) | constant | ×0 | ×0 |  | `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:16-23` |

<a id="interface-openZettelkasten"></a>

**`openZettelkasten`** · `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:32-37` · function · ×2 files · ×2 uses

```tsx
export function openZettelkasten(note?: string)
```

Show the zettelkasten on top, at `note` or where it was left.

<a id="interface-zettelkastenView"></a>

**`zettelkastenView`** · `src/frontend/features/zettelkasten/snapZettelkastenView.tsx:16-23` · constant · ×0 files · ×0 uses

```tsx
export const zettelkastenView
```
