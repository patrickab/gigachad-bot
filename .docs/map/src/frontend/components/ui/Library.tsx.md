# `src/frontend/components/ui/Library.tsx`

Shared look of a searchable list of entries in folding sections, for the sidebar and wide windows.

Consumes:
- Disclosure, list row title style and side panel scrolling

Provides:
- Search field, sections, card grid, entry cards and the head of an entry's page

Facts:
- Layout follows the width of the library box, not of the window
- A card's whole area opens it; its actions show on hover or focus and always on touch
- The caller holds and filters the data; only which sections are open is kept here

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
- [`src/frontend/features/pi/factory/FactoryCompanion.tsx`](../../features/pi/factory/FactoryCompanion.tsx.md)
- [`src/frontend/features/pi/factory/FactoryOverview.tsx`](../../features/pi/factory/FactoryOverview.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/findings/FindingsOverview.tsx`](../../features/pi/findings/FindingsOverview.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../../features/pi/repo-map/RepoDocs.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoGraph.tsx`](../../features/pi/repo-map/RepoGraph.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoMapSidebar.tsx`](../../features/pi/repo-map/RepoMapSidebar.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoNodePage.tsx`](../../features/pi/repo-map/RepoNodePage.tsx.md)
- [`src/frontend/features/pi/session-page/News.tsx`](../../features/pi/session-page/News.tsx.md)
- [`src/frontend/features/pi/session-page/Orchestrators.tsx`](../../features/pi/session-page/Orchestrators.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/schedules/ScheduledTasks.tsx`](../../features/schedules/ScheduledTasks.tsx.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../features/threads/DecisionCard.tsx.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](../../features/zettelkasten/Note.tsx.md)
- [`src/frontend/features/zettelkasten/Zettelkasten.tsx`](../../features/zettelkasten/Zettelkasten.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LIBRARY_CLASS`](#interface-LIBRARY_CLASS) | constant | ×12 | ×16 | The box around a library. Its parts take their layout from the width of this box. | `src/frontend/components/ui/Library.tsx:12` |
| [`LibraryNote`](#interface-LibraryNote) | function | ×11 | ×44 | A quiet line in place of cards. | `src/frontend/components/ui/Library.tsx:39-41` |
| [`LIBRARY_ICON_CLASS`](#interface-LIBRARY_ICON_CLASS) | constant | ×8 | ×16 | Icon buttons on a card or a section's row. | `src/frontend/components/ui/Library.tsx:16` |
| [`LibraryPageHead`](#interface-LibraryPageHead) | function | ×8 | ×10 | The top row of a card's page: where the page belongs and its actions. | `src/frontend/components/ui/Library.tsx:116-123` |
| [`LibraryScroll`](#interface-LibraryScroll) | function | ×8 | ×20 | The scrolling part below the search or a page's head. | `src/frontend/components/ui/Library.tsx:34-36` |
| [`LibrarySearch`](#interface-LibrarySearch) | function | ×5 | ×5 |  | `src/frontend/components/ui/Library.tsx:23-31` |
| [`LibrarySection`](#interface-LibrarySection) | function | ×4 | ×10 | Cards under a name that folds them away. | `src/frontend/components/ui/Library.tsx:44-60` |
| [`LibraryCard`](#interface-LibraryCard) | function | ×3 | ×4 | An entry that opens something as a whole: title, summary and a quiet last line. | `src/frontend/components/ui/Library.tsx:73-113` |
| [`LIBRARY_CARD_CLASS`](#interface-LIBRARY_CARD_CLASS) | constant | ×2 | ×2 | The surface of a card, for content that is no `LibraryCard`. | `src/frontend/components/ui/Library.tsx:14` |
| [`LibraryCards`](#interface-LibraryCards) | function | ×2 | ×6 | The cards of a section, each to be given in an `&lt;li>`: one below the other when narrow, in columns when wide. | `src/frontend/components/ui/Library.tsx:63-65` |

<a id="interface-LIBRARY_CLASS"></a>

**`LIBRARY_CLASS`** · `src/frontend/components/ui/Library.tsx:12` · constant · ×12 files · ×16 uses

```tsx
export const LIBRARY_CLASS
```

The box around a library. Its parts take their layout from the width of this box.

<a id="interface-LibraryNote"></a>

**`LibraryNote`** · `src/frontend/components/ui/Library.tsx:39-41` · function · ×11 files · ×44 uses

```tsx
export function LibraryNote({ children }: { children: ReactNode })
```

A quiet line in place of cards.

<a id="interface-LIBRARY_ICON_CLASS"></a>

**`LIBRARY_ICON_CLASS`** · `src/frontend/components/ui/Library.tsx:16` · constant · ×8 files · ×16 uses

```tsx
export const LIBRARY_ICON_CLASS
```

Icon buttons on a card or a section's row.

<a id="interface-LibraryPageHead"></a>

**`LibraryPageHead`** · `src/frontend/components/ui/Library.tsx:116-123` · function · ×8 files · ×10 uses

```tsx
export function LibraryPageHead({ place, actions }: { place?: ReactNode; actions?: ReactNode })
```

The top row of a card's page: where the page belongs and its actions.

<a id="interface-LibraryScroll"></a>

**`LibraryScroll`** · `src/frontend/components/ui/Library.tsx:34-36` · function · ×8 files · ×20 uses

```tsx
export function LibraryScroll({ children }: { children: ReactNode })
```

The scrolling part below the search or a page's head.

<a id="interface-LibrarySearch"></a>

**`LibrarySearch`** · `src/frontend/components/ui/Library.tsx:23-31` · function · ×5 files · ×5 uses

```tsx
export function LibrarySearch({ label, query, onQuery, actions }: { label: string; query: string; onQuery: (query: string) => void; actions?: ReactNode })
```

<a id="interface-LibrarySection"></a>

**`LibrarySection`** · `src/frontend/components/ui/Library.tsx:44-60` · function · ×4 files · ×10 uses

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

**`LibraryCard`** · `src/frontend/components/ui/Library.tsx:73-113` · function · ×3 files · ×4 uses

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
  /** Whether what it opens is on screen beside the library. Left out for a card on its own, which is drawn with a box. */
  isShown?: boolean
  onOpen: () => void
})
```

An entry that opens something as a whole: title, summary and a quiet last line.

- `control` always shows at the top right
- `actions` show on hover or focus

<a id="interface-LIBRARY_CARD_CLASS"></a>

**`LIBRARY_CARD_CLASS`** · `src/frontend/components/ui/Library.tsx:14` · constant · ×2 files · ×2 uses

```tsx
export const LIBRARY_CARD_CLASS
```

The surface of a card, for content that is no `LibraryCard`.

<a id="interface-LibraryCards"></a>

**`LibraryCards`** · `src/frontend/components/ui/Library.tsx:63-65` · function · ×2 files · ×6 uses

```tsx
export function LibraryCards({ label, children }: { label?: string; children: ReactNode })
```

The cards of a section, each to be given in an `<li>`: one below the other when narrow, in columns when wide.
