# `src/frontend/features/pi/FoldedContext.tsx`

Works out which conversation turns an agent folded out of its context and draws the row that stands in for them

An agent harness (the program running the model) can replace a range of older conversation with a summary to save context. The transcript mirrors this: a closed fold hides its turns behind one row, and opening it brings them back, so a person sees what the model still sees.

Consumes:
- `contextFolded` thread items naming an inclusive range by first and last item id, with summary, ledger and nested child folds
- A map from item id to turn index, built by the transcript
- Token label and scroll-holding helpers shared with the pruned-context rows

Provides:
- Placement of folds on turns, the set of hidden turns, and where each fold's row goes
- The folds to open, outermost first, so a given turn becomes visible
- The fold row itself, with summary and ledger when open

Invariants:
- A fold is identified by its range: a later fold of the same range replaces the earlier one
- A fold whose range names an unknown item is left out, never placed approximately
- A fold never lists itself as a child, else it would become its own parent

Facts:
- No harness is named here: any harness that emits the neutral items gets folds
- A child's row shows only while its parent is open, and comes before the parent's row
- Freed characters are the folded items' text minus summary and ledger; items that are no model context count zero
- Open state is not kept here: the caller passes the set of open fold ids

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/Collapse.tsx`](../../components/ui/Collapse.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FoldRow`](#interface-FoldRow) | function | ×1 | ×1 | One line while closed; open, it shows the fold's summary and ledger. | `src/frontend/features/pi/FoldedContext.tsx:142-174` |
| [`foldIndex`](#interface-foldIndex) | function | ×1 | ×1 | The folds of a transcript's `items`. `turnOfItem` gives the index of the turn each item sits in; a fold whose range… | `src/frontend/features/pi/FoldedContext.tsx:53-91` |
| [`foldRows`](#interface-foldRows) | function | ×1 | ×1 | The fold rows before the turn at each index, `turnCount` for after the last turn. A child's row shows only while its… | `src/frontend/features/pi/FoldedContext.tsx:114-127` |
| [`foldsCovering`](#interface-foldsCovering) | function | ×1 | ×1 | The ids of the folds to open so that the turn at index `turn` shows, outermost first. | `src/frontend/features/pi/FoldedContext.tsx:130-139` |
| [`hiddenTurns`](#interface-hiddenTurns) | function | ×1 | ×1 | The indices of the turns hidden while the folds `open` are open: a closed fold hides its range, an open one its closed… | `src/frontend/features/pi/FoldedContext.tsx:94-108` |
| [`FoldIndex`](#interface-FoldIndex) | interface | ×0 | ×0 |  | `src/frontend/features/pi/FoldedContext.tsx:31-35` |
| [`FoldInfo`](#interface-FoldInfo) | interface | ×0 | ×0 |  | `src/frontend/features/pi/FoldedContext.tsx:11-29` |

<a id="interface-FoldRow"></a>

**`FoldRow`** · `src/frontend/features/pi/FoldedContext.tsx:142-174` · function · ×1 files · ×1 uses

```tsx
export function FoldRow({ fold, open, onToggle }: { fold: FoldInfo; open: boolean; onToggle: (id: string) => void })
```

One line while closed; open, it shows the fold's summary and ledger.

<a id="interface-foldIndex"></a>

**`foldIndex`** · `src/frontend/features/pi/FoldedContext.tsx:53-91` · function · ×1 files · ×1 uses

```tsx
export function foldIndex(items: readonly ThreadItem[], turnOfItem: ReadonlyMap<string, number>): FoldIndex
```

The folds of a transcript's `items`. `turnOfItem` gives the index of the turn each item sits in; a fold whose range names an
unknown item is left out.

<a id="interface-foldRows"></a>

**`foldRows`** · `src/frontend/features/pi/FoldedContext.tsx:114-127` · function · ×1 files · ×1 uses

```tsx
export function foldRows(index: FoldIndex, open: ReadonlySet<string>, turnCount: number, hidden: ReadonlySet<number> = hiddenTurns(index, open)): Map<number, FoldInfo[]>
```

The fold rows before the turn at each index, `turnCount` for after the last turn. A child's row shows only while its parent is
open, and before the parent's.

<a id="interface-foldsCovering"></a>

**`foldsCovering`** · `src/frontend/features/pi/FoldedContext.tsx:130-139` · function · ×1 files · ×1 uses

```tsx
export function foldsCovering(index: FoldIndex, turn: number): string[]
```

The ids of the folds to open so that the turn at index `turn` shows, outermost first.

<a id="interface-hiddenTurns"></a>

**`hiddenTurns`** · `src/frontend/features/pi/FoldedContext.tsx:94-108` · function · ×1 files · ×1 uses

```tsx
export function hiddenTurns(index: FoldIndex, open: ReadonlySet<string>): Set<number>
```

The indices of the turns hidden while the folds `open` are open: a closed fold hides its range, an open one its closed children's.

<a id="interface-FoldIndex"></a>

**`FoldIndex`** · `src/frontend/features/pi/FoldedContext.tsx:31-35` · interface · ×0 files · ×0 uses

```tsx
export interface FoldIndex
```

<a id="interface-FoldInfo"></a>

**`FoldInfo`** · `src/frontend/features/pi/FoldedContext.tsx:11-29` · interface · ×0 files · ×0 uses

```tsx
export interface FoldInfo
```
