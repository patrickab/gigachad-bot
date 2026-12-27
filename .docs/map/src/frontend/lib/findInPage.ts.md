# `src/frontend/lib/findInPage.ts`

Finds text in what the page shows, for the find bar (components/ui/FindBar).

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/FindBar.tsx`](../components/ui/FindBar.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../hooks/useCameraGestures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAMERA_REVEAL_EVENT`](#interface-CAMERA_REVEAL_EVENT) | constant | ×2 | ×2 | Sent by `revealHit` to whatever clips a hit without scrolling, which may be a surface with a camera of its own. Such a… | `src/frontend/lib/findInPage.ts:19` |
| [`MAIN_OPENED_EVENT`](#interface-MAIN_OPENED_EVENT) | constant | ×2 | ×2 | Sent on the window once the user opened something in a tab: they go on there, wherever they opened it from. Not for a… | `src/frontend/lib/findInPage.ts:22` |
| [`Direction`](#interface-Direction) | type | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:97` |
| [`FoldedHit`](#interface-FoldedHit) | interface | ×1 | ×3 | The `ordinal`-th hit in the text of a folded turn. | `src/frontend/lib/findInPage.ts:49-56` |
| [`FoldingColumn`](#interface-FoldingColumn) | interface | ×1 | ×1 | A column of turns, each in an element with its key as `data-turn-key`. | `src/frontend/lib/findInPage.ts:39-46` |
| [`Hit`](#interface-Hit) | type | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:58` |
| [`MAX_HITS`](#interface-MAX_HITS) | constant | ×1 | ×2 | More hits than anyone steps through; a one-letter query on a long page stays fast. | `src/frontend/lib/findInPage.ts:10` |
| [`MODAL`](#interface-MODAL) | constant | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:76` |
| [`REVEAL_EVENT`](#interface-REVEAL_EVENT) | constant | ×1 | ×1 | Sent to a scroll container right before `revealHit` moves it for the reader: one that follows its end stops doing so. | `src/frontend/lib/findInPage.ts:13` |
| [`areaAt`](#interface-areaAt) | function | ×1 | ×1 | The area of `areas` a press on `target` or a focus there makes the active one. Undefined for what floats over the page,… | `src/frontend/lib/findInPage.ts:87-89` |
| [`areaBox`](#interface-areaBox) | function | ×1 | ×1 | Where an area lies: the main one is the shown tab's. | `src/frontend/lib/findInPage.ts:92-95` |
| [`findAreas`](#interface-findAreas) | function | ×1 | ×4 | The areas on the page, each searched on its own: the innermost open modal alone, else the main one, which is the body,… | `src/frontend/lib/findInPage.ts:80-84` |
| [`findInPage`](#interface-findInPage) | function | ×1 | ×4 | The shown places of `query` in `area`, without the areas inside it, in document order: the `MAX_HITS` around the text… | `src/frontend/lib/findInPage.ts:154-232` |
| [`firstHitInView`](#interface-firstHitInView) | function | ×1 | ×3 | Where a new search starts: the first hit in view, else the first in a collapsed card there, else the first. `clearTop`… | `src/frontend/lib/findInPage.ts:284-286` |
| [`isFolded`](#interface-isFolded) | constant | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:60` |
| [`isInView`](#interface-isInView) | function | ×1 | ×2 | Whether the reader sees `hit`, by its middle: neither clipped by a box around it nor above `clearTop`, where the find… | `src/frontend/lib/findInPage.ts:275-281` |
| [`isShown`](#interface-isShown) | function | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:117-119` |
| [`neighbourArea`](#interface-neighbourArea) | function | ×1 | ×1 | The area nearest to `from` in a direction. Each other area lies in one: that of the longer way between the middles. | `src/frontend/lib/findInPage.ts:100-110` |
| [`registerFoldingColumn`](#interface-registerFoldingColumn) | function | ×1 | ×1 | Has the folded turns of `element` searched; returns the end of it. | `src/frontend/lib/findInPage.ts:71-74` |
| [`revealHit`](#interface-revealHit) | function | ×1 | ×1 | Center `hit` in every scroll container and camera surface around it that does not show it. What lies above `clearTop`… | `src/frontend/lib/findInPage.ts:334-364` |
| [`turnKeyOf`](#interface-turnKeyOf) | function | ×1 | ×3 | The key of the turn `hit` is in, undefined outside of every column. | `src/frontend/lib/findInPage.ts:63-65` |
| [`FoldedTurn`](#interface-FoldedTurn) | interface | ×0 | ×0 | A turn whose text the page does not show, or shows the head of only. | `src/frontend/lib/findInPage.ts:30-36` |

<a id="interface-CAMERA_REVEAL_EVENT"></a>

**`CAMERA_REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:19` · constant · ×2 files · ×2 uses

```ts
export const CAMERA_REVEAL_EVENT
```

Sent by `revealHit` to whatever clips a hit without scrolling, which may be a surface with a camera of its own.
Such a surface calls `preventDefault` and glides by `detail`, in screen px; zero, for a hit in view, ends a glide to a former hit.

<a id="interface-MAIN_OPENED_EVENT"></a>

**`MAIN_OPENED_EVENT`** · `src/frontend/lib/findInPage.ts:22` · constant · ×2 files · ×2 uses

```ts
export const MAIN_OPENED_EVENT
```

Sent on the window once the user opened something in a tab: they go on there, wherever they opened it from. Not for a rename or a first save.

<a id="interface-Direction"></a>

**`Direction`** · `src/frontend/lib/findInPage.ts:97` · type · ×1 files · ×1 uses

```ts
export type Direction
```

<a id="interface-FoldedHit"></a>

**`FoldedHit`** · `src/frontend/lib/findInPage.ts:49-56` · interface · ×1 files · ×3 uses

```ts
export interface FoldedHit
```

The `ordinal`-th hit in the text of a folded turn.

<a id="interface-FoldingColumn"></a>

**`FoldingColumn`** · `src/frontend/lib/findInPage.ts:39-46` · interface · ×1 files · ×1 uses

```ts
export interface FoldingColumn
```

A column of turns, each in an element with its key as `data-turn-key`.

<a id="interface-Hit"></a>

**`Hit`** · `src/frontend/lib/findInPage.ts:58` · type · ×1 files · ×12 uses

```ts
export type Hit
```

<a id="interface-MAX_HITS"></a>

**`MAX_HITS`** · `src/frontend/lib/findInPage.ts:10` · constant · ×1 files · ×2 uses

```ts
export const MAX_HITS
```

More hits than anyone steps through; a one-letter query on a long page stays fast.

<a id="interface-MODAL"></a>

**`MODAL`** · `src/frontend/lib/findInPage.ts:76` · constant · ×1 files · ×1 uses

```ts
export const MODAL
```

<a id="interface-REVEAL_EVENT"></a>

**`REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:13` · constant · ×1 files · ×1 uses

```ts
export const REVEAL_EVENT
```

Sent to a scroll container right before `revealHit` moves it for the reader: one that follows its end stops doing so.

<a id="interface-areaAt"></a>

**`areaAt`** · `src/frontend/lib/findInPage.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function areaAt(target: Element, areas: readonly Element[]): Element | undefined
```

The area of `areas` a press on `target` or a focus there makes the active one. Undefined for what floats over the page, e.g. a menu.

<a id="interface-areaBox"></a>

**`areaBox`** · `src/frontend/lib/findInPage.ts:92-95` · function · ×1 files · ×1 uses

```ts
export function areaBox(area: Element): DOMRect
```

Where an area lies: the main one is the shown tab's.

<a id="interface-findAreas"></a>

**`findAreas`** · `src/frontend/lib/findInPage.ts:80-84` · function · ×1 files · ×4 uses

```ts
export function findAreas(): Element[]
```

The areas on the page, each searched on its own: the innermost open modal alone, else the main one, which is the body, and the marked ones.

<a id="interface-findInPage"></a>

**`findInPage`** · `src/frontend/lib/findInPage.ts:154-232` · function · ×1 files · ×4 uses

```ts
export function findInPage(query: string, area: Element = findAreas()[0]): Hit[]
```

The shown places of `query` in `area`, without the areas inside it, in document order: the `MAX_HITS` around the text on screen when there are more.

<a id="interface-firstHitInView"></a>

**`firstHitInView`** · `src/frontend/lib/findInPage.ts:284-286` · function · ×1 files · ×3 uses

```ts
export function firstHitInView(hits: readonly Hit[], clearTop = 0): number
```

Where a new search starts: the first hit in view, else the first in a collapsed card there, else the first. `clearTop` as in `isInView`.

<a id="interface-isFolded"></a>

**`isFolded`** · `src/frontend/lib/findInPage.ts:60` · constant · ×1 files · ×12 uses

```ts
export const isFolded
```

<a id="interface-isInView"></a>

**`isInView`** · `src/frontend/lib/findInPage.ts:275-281` · function · ×1 files · ×2 uses

```ts
export function isInView(hit: Hit, clearTop = 0): boolean
```

Whether the reader sees `hit`, by its middle: neither clipped by a box around it nor above `clearTop`, where the find bar covers it.

<a id="interface-isShown"></a>

**`isShown`** · `src/frontend/lib/findInPage.ts:117-119` · function · ×1 files · ×1 uses

```ts
export function isShown(element: Element): boolean
```

<a id="interface-neighbourArea"></a>

**`neighbourArea`** · `src/frontend/lib/findInPage.ts:100-110` · function · ×1 files · ×1 uses

```ts
export function neighbourArea(from: Element, direction: Direction, areas: readonly Element[]): Element | undefined
```

The area nearest to `from` in a direction. Each other area lies in one: that of the longer way between the middles.

<a id="interface-registerFoldingColumn"></a>

**`registerFoldingColumn`** · `src/frontend/lib/findInPage.ts:71-74` · function · ×1 files · ×1 uses

```ts
export function registerFoldingColumn(element: Element, column: FoldingColumn): () => void
```

Has the folded turns of `element` searched; returns the end of it.

<a id="interface-revealHit"></a>

**`revealHit`** · `src/frontend/lib/findInPage.ts:334-364` · function · ×1 files · ×1 uses

```ts
export function revealHit(hit: Range, clearTop = 0): void
```

Center `hit` in every scroll container and camera surface around it that does not show it.
What lies above `clearTop` in the window is covered, by the find bar, and counts as not shown.
Scrolling is instant, so quick steps never race; a camera glides, and a next reveal takes over from where it is.

<a id="interface-turnKeyOf"></a>

**`turnKeyOf`** · `src/frontend/lib/findInPage.ts:63-65` · function · ×1 files · ×3 uses

```ts
export function turnKeyOf(hit: Hit): string | undefined
```

The key of the turn `hit` is in, undefined outside of every column.

<a id="interface-FoldedTurn"></a>

**`FoldedTurn`** · `src/frontend/lib/findInPage.ts:30-36` · interface · ×0 files · ×0 uses

```ts
export interface FoldedTurn
```

A turn whose text the page does not show, or shows the head of only.
