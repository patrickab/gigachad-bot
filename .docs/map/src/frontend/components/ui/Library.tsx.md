# `src/frontend/components/ui/Library.tsx`

The look of a library: a searchable list of entries in sections, and the page of one. Memory, zettelkasten, scheduled…

## Directory

- [`src/frontend/components/ui/`](../ui.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](Disclosure.tsx.md)
- [`src/frontend/components/ui/ListRow.tsx`](ListRow.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](SidePanel.tsx.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/ui/EditorPage.tsx`](EditorPage.tsx.md)
- [`src/frontend/features/factory/AgentPage.tsx`](../../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryGraphPage.tsx`](../../features/factory/panel/FactoryGraphPage.tsx.md)
- [`src/frontend/features/factory/panel/FactoryItemPage.tsx`](../../features/factory/panel/FactoryItemPage.tsx.md)
- [`src/frontend/features/factory/panel/FactorySidebar.tsx`](../../features/factory/panel/FactorySidebar.tsx.md)
- [`src/frontend/features/memory/MemoryLibrary.tsx`](../../features/memory/MemoryLibrary.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../../features/pi/ThreadWidgets.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](../../features/zettelkasten/Note.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](../../features/zettelkasten/Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LIBRARY_CLASS`](#interface-LIBRARY_CLASS) | constant | ×9 | ×9 | The box around a library: the container its parts measure themselves by, on the sidebar's surface also in a window,… | `src/frontend/components/ui/Library.tsx:13` |
| [`LIBRARY_ICON_CLASS`](#interface-LIBRARY_ICON_CLASS) | constant | ×5 | ×12 | Icon buttons on a card or a section's row. | `src/frontend/components/ui/Library.tsx:17` |
| [`LibraryNote`](#interface-LibraryNote) | function | ×5 | ×20 | A quiet line in place of cards, e.g. "No matches". | `src/frontend/components/ui/Library.tsx:41-43` |
| [`LibraryPageHead`](#interface-LibraryPageHead) | function | ×5 | ×5 | The top row of a card's page: where the page belongs and its actions. | `src/frontend/components/ui/Library.tsx:118-125` |
| [`LibraryScroll`](#interface-LibraryScroll) | function | ×4 | ×10 | The scrolling part below the search or a page's head. | `src/frontend/components/ui/Library.tsx:36-38` |
| [`LibrarySearch`](#interface-LibrarySearch) | function | ×4 | ×4 | The search line with the library's `actions` at its right. | `src/frontend/components/ui/Library.tsx:25-33` |
| [`LibrarySection`](#interface-LibrarySection) | function | ×4 | ×10 | Cards under a name that folds them away. | `src/frontend/components/ui/Library.tsx:46-62` |
| [`LibraryCard`](#interface-LibraryCard) | function | ×3 | ×4 | An entry that opens something as a whole: title, summary and a quiet last line. In a list it has no box, on its own it… | `src/frontend/components/ui/Library.tsx:75-115` |
| [`LIBRARY_CARD_CLASS`](#interface-LIBRARY_CARD_CLASS) | constant | ×2 | ×2 | The surface of a card, for one that is no `LibraryCard`, e.g. a text edited in place. | `src/frontend/components/ui/Library.tsx:15` |
| [`LibraryCards`](#interface-LibraryCards) | function | ×2 | ×6 | The cards of a section, each in an `&lt;li>`: one below the other in the sidebar, in columns in a wide window. Only space… | `src/frontend/components/ui/Library.tsx:65-67` |

<a id="interface-LIBRARY_CLASS"></a>

**`LIBRARY_CLASS`** · `src/frontend/components/ui/Library.tsx:13` · constant · ×9 files · ×9 uses

```tsx
export const LIBRARY_CLASS
```

The box around a library: the container its parts measure themselves by, on the sidebar's surface also in a window, whose own has the color of a card.

<a id="interface-LIBRARY_ICON_CLASS"></a>

**`LIBRARY_ICON_CLASS`** · `src/frontend/components/ui/Library.tsx:17` · constant · ×5 files · ×12 uses

```tsx
export const LIBRARY_ICON_CLASS
```

Icon buttons on a card or a section's row.

<a id="interface-LibraryNote"></a>

**`LibraryNote`** · `src/frontend/components/ui/Library.tsx:41-43` · function · ×5 files · ×20 uses

```tsx
export function LibraryNote({ children }: { children: ReactNode })
```

A quiet line in place of cards, e.g. "No matches".

<a id="interface-LibraryPageHead"></a>

**`LibraryPageHead`** · `src/frontend/components/ui/Library.tsx:118-125` · function · ×5 files · ×5 uses

```tsx
export function LibraryPageHead({ place, actions }: { place?: ReactNode; actions?: ReactNode })
```

The top row of a card's page: where the page belongs and its actions.

<a id="interface-LibraryScroll"></a>

**`LibraryScroll`** · `src/frontend/components/ui/Library.tsx:36-38` · function · ×4 files · ×10 uses

```tsx
export function LibraryScroll({ children }: { children: ReactNode })
```

The scrolling part below the search or a page's head.

<a id="interface-LibrarySearch"></a>

**`LibrarySearch`** · `src/frontend/components/ui/Library.tsx:25-33` · function · ×4 files · ×4 uses

```tsx
export function LibrarySearch({ label, query, onQuery, actions }: { label: string; query: string; onQuery: (query: string) => void; actions?: ReactNode })
```

The search line with the library's `actions` at its right.

<a id="interface-LibrarySection"></a>

**`LibrarySection`** · `src/frontend/components/ui/Library.tsx:46-62` · function · ×4 files · ×10 uses

```tsx
export function LibrarySection({ name, count, actions, defaultOpen = true, onOpenChange, children }: {
  name: string
  count: number
  actions?: ReactNode
  defaultOpen?: boolean
  onOpenChange?: (isOpen: boolean) => void
  children: ReactNode
})
```

Cards under a name that folds them away.

<a id="interface-LibraryCard"></a>

**`LibraryCard`** · `src/frontend/components/ui/Library.tsx:75-115` · function · ×3 files · ×4 uses

```tsx
export function LibraryCard({ title, summary, label, control, footer, footerEnd, actions, isMuted = false, isShown, onOpen }: {
  title: string
  summary?: ReactNode
  /** Accessible name, by default the title with the summary. */
  label?: string
  control?: ReactNode
  footer?: ReactNode
  /** At the right of `footer`; gives way to `actions` while they show. */
  footerEnd?: ReactNode
  actions?: ReactNode
  isMuted?: boolean
  /** What it opens is on screen beside the library: its title is brighter than the others. Left out for a card on its own, which is always bright and has a box. */
  isShown?: boolean
  onOpen: () => void
})
```

An entry that opens something as a whole: title, summary and a quiet last line. In a list it has no box, on its own it is a card.

- `control` always shows at its top right: a state or a switch
- `actions` show on hover or focus: in the line of `footer`, which has their space until then, or without one beside the title, where it is kept

<a id="interface-LIBRARY_CARD_CLASS"></a>

**`LIBRARY_CARD_CLASS`** · `src/frontend/components/ui/Library.tsx:15` · constant · ×2 files · ×2 uses

```tsx
export const LIBRARY_CARD_CLASS
```

The surface of a card, for one that is no `LibraryCard`, e.g. a text edited in place.

<a id="interface-LibraryCards"></a>

**`LibraryCards`** · `src/frontend/components/ui/Library.tsx:65-67` · function · ×2 files · ×6 uses

```tsx
export function LibraryCards({ label, children }: { label?: string; children: ReactNode })
```

The cards of a section, each in an `<li>`: one below the other in the sidebar, in columns in a wide window. Only space parts them.
