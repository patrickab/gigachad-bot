# `src/frontend/lib/findInPage.ts`

The search engine of find-in-page: finds text in what the page shows and scrolls or pans to a hit.

The page is searched area by area: the open modal alone, else the body and each marked area. Hidden text is no hit, except in collapsed conversation turns, which register themselves and are unfolded to show a hit.

Consumes:
- The DOM, with `data-find-area`, `data-turn-key` and `data-find-bar` marks
- Folding columns, which list their folded turns as markdown and unfold them

Provides:
- Hits as DOM ranges or folded-turn places, the first one in view, and revealing a hit
- The areas, their boxes and the neighbouring area in a direction
- Events that tell scrollers and camera surfaces that a hit is about to be revealed

Invariants:
- A hit may span inline markup but not two blocks; elements outside the listed inline tags count as blocks

State:
- Registered folding columns by element, and a cache of the text of folded turns

Facts:
- The query is taken literally, ignoring case and the kind and length of whitespace
- Folded text is only roughly what is shown: formulas and tables stay as written
- Beyond 1000 hits, those around the view are kept
- A scroller's vertical padding counts as covered by what floats over it
- A box clipping sideways gets the camera event; cancelling it means the surface glides there itself

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/FindBar.tsx`](../components/ui/FindBar.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/features/editor/diff/useDiffScroll.ts`](../features/editor/diff/useDiffScroll.ts.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../features/navigation/TabManager.tsx.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../hooks/useCameraGestures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAMERA_REVEAL_EVENT`](#interface-CAMERA_REVEAL_EVENT) | constant | ×2 | ×2 | Sent by `revealHit` to a box that clips a hit without scrolling. A surface with a camera calls `preventDefault` and… | `src/frontend/lib/findInPage.ts:13` |
| [`MAIN_OPENED_EVENT`](#interface-MAIN_OPENED_EVENT) | constant | ×2 | ×2 | Sent on the window once the user opened something in a tab. | `src/frontend/lib/findInPage.ts:16` |
| [`REVEAL_EVENT`](#interface-REVEAL_EVENT) | constant | ×2 | ×3 | Sent to a scroll container right before `revealHit` moves it: one that follows its end or holds a place has to let go. | `src/frontend/lib/findInPage.ts:7` |
| [`Direction`](#interface-Direction) | type | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:89` |
| [`FoldedHit`](#interface-FoldedHit) | interface | ×1 | ×3 | The `ordinal`-th hit in the text of a folded turn. | `src/frontend/lib/findInPage.ts:42-49` |
| [`FoldingColumn`](#interface-FoldingColumn) | interface | ×1 | ×1 | A column of turns, each in an element with its key as `data-turn-key`. | `src/frontend/lib/findInPage.ts:33-39` |
| [`Hit`](#interface-Hit) | type | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:51` |
| [`MAX_HITS`](#interface-MAX_HITS) | constant | ×1 | ×2 |  | `src/frontend/lib/findInPage.ts:4` |
| [`MODAL`](#interface-MODAL) | constant | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:68` |
| [`areaAt`](#interface-areaAt) | function | ×1 | ×1 | The innermost area around `target`, undefined for what floats over the page, e.g. a menu. | `src/frontend/lib/findInPage.ts:79-81` |
| [`areaBox`](#interface-areaBox) | function | ×1 | ×1 | The box of an area, of the shown tab for the main one. | `src/frontend/lib/findInPage.ts:84-87` |
| [`findAreas`](#interface-findAreas) | function | ×1 | ×4 | The areas searched on their own: the innermost open modal alone, else the body as the main area, then the marked ones. | `src/frontend/lib/findInPage.ts:72-76` |
| [`findInPage`](#interface-findInPage) | function | ×1 | ×4 | The places of `query` in `area`, without the areas inside it, in document order. A hit may span inline markup, never… | `src/frontend/lib/findInPage.ts:148-226` |
| [`firstHitInView`](#interface-firstHitInView) | function | ×1 | ×3 | The first hit in view, else the first in a collapsed card there, else 0. `clearTop` as in `isInView`. | `src/frontend/lib/findInPage.ts:277-279` |
| [`isFolded`](#interface-isFolded) | constant | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:53` |
| [`isInView`](#interface-isInView) | function | ×1 | ×2 | Whether the reader sees the middle of `hit`. What lies above `clearTop` in the window is covered. | `src/frontend/lib/findInPage.ts:268-274` |
| [`isShown`](#interface-isShown) | function | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:109-111` |
| [`neighbourArea`](#interface-neighbourArea) | function | ×1 | ×1 | The nearest area in a direction, by the middles. Each area lies in one direction only, that of its longer way. | `src/frontend/lib/findInPage.ts:92-102` |
| [`registerFoldingColumn`](#interface-registerFoldingColumn) | function | ×1 | ×1 | Has the folded turns of `element` searched until the returned function is called. | `src/frontend/lib/findInPage.ts:63-66` |
| [`revealHit`](#interface-revealHit) | function | ×1 | ×1 | Centers `hit` in every scroll container and camera surface around it that does not show it. `clearTop` as in `isInView`. | `src/frontend/lib/findInPage.ts:320-350` |
| [`turnKeyOf`](#interface-turnKeyOf) | function | ×1 | ×3 |  | `src/frontend/lib/findInPage.ts:55-57` |
| [`FoldedTurn`](#interface-FoldedTurn) | interface | ×0 | ×0 | A turn of which the page shows nothing or only the head. | `src/frontend/lib/findInPage.ts:24-30` |

<a id="interface-CAMERA_REVEAL_EVENT"></a>

**`CAMERA_REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:13` · constant · ×2 files · ×2 uses

```ts
export const CAMERA_REVEAL_EVENT
```

Sent by `revealHit` to a box that clips a hit without scrolling. A surface with a camera calls `preventDefault` and
glides by `detail`, in screen px; zero ends a glide to a former hit.

<a id="interface-MAIN_OPENED_EVENT"></a>

**`MAIN_OPENED_EVENT`** · `src/frontend/lib/findInPage.ts:16` · constant · ×2 files · ×2 uses

```ts
export const MAIN_OPENED_EVENT
```

Sent on the window once the user opened something in a tab.

<a id="interface-REVEAL_EVENT"></a>

**`REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:7` · constant · ×2 files · ×3 uses

```ts
export const REVEAL_EVENT
```

Sent to a scroll container right before `revealHit` moves it: one that follows its end or holds a place has to let go.

<a id="interface-Direction"></a>

**`Direction`** · `src/frontend/lib/findInPage.ts:89` · type · ×1 files · ×1 uses

```ts
export type Direction
```

<a id="interface-FoldedHit"></a>

**`FoldedHit`** · `src/frontend/lib/findInPage.ts:42-49` · interface · ×1 files · ×3 uses

```ts
export interface FoldedHit
```

The `ordinal`-th hit in the text of a folded turn.

<a id="interface-FoldingColumn"></a>

**`FoldingColumn`** · `src/frontend/lib/findInPage.ts:33-39` · interface · ×1 files · ×1 uses

```ts
export interface FoldingColumn
```

A column of turns, each in an element with its key as `data-turn-key`.

<a id="interface-Hit"></a>

**`Hit`** · `src/frontend/lib/findInPage.ts:51` · type · ×1 files · ×12 uses

```ts
export type Hit
```

<a id="interface-MAX_HITS"></a>

**`MAX_HITS`** · `src/frontend/lib/findInPage.ts:4` · constant · ×1 files · ×2 uses

```ts
export const MAX_HITS
```

<a id="interface-MODAL"></a>

**`MODAL`** · `src/frontend/lib/findInPage.ts:68` · constant · ×1 files · ×1 uses

```ts
export const MODAL
```

<a id="interface-areaAt"></a>

**`areaAt`** · `src/frontend/lib/findInPage.ts:79-81` · function · ×1 files · ×1 uses

```ts
export function areaAt(target: Element, areas: readonly Element[]): Element | undefined
```

The innermost area around `target`, undefined for what floats over the page, e.g. a menu.

<a id="interface-areaBox"></a>

**`areaBox`** · `src/frontend/lib/findInPage.ts:84-87` · function · ×1 files · ×1 uses

```ts
export function areaBox(area: Element): DOMRect
```

The box of an area, of the shown tab for the main one.

<a id="interface-findAreas"></a>

**`findAreas`** · `src/frontend/lib/findInPage.ts:72-76` · function · ×1 files · ×4 uses

```ts
export function findAreas(): Element[]
```

The areas searched on their own: the innermost open modal alone, else the body as the main area, then the marked ones.

<a id="interface-findInPage"></a>

**`findInPage`** · `src/frontend/lib/findInPage.ts:148-226` · function · ×1 files · ×4 uses

```ts
export function findInPage(query: string, area: Element = findAreas()[0]): Hit[]
```

The places of `query` in `area`, without the areas inside it, in document order. A hit may span inline markup, never two
blocks. Of more than `MAX_HITS` those around the text on screen.

<a id="interface-firstHitInView"></a>

**`firstHitInView`** · `src/frontend/lib/findInPage.ts:277-279` · function · ×1 files · ×3 uses

```ts
export function firstHitInView(hits: readonly Hit[], clearTop = 0): number
```

The first hit in view, else the first in a collapsed card there, else 0. `clearTop` as in `isInView`.

<a id="interface-isFolded"></a>

**`isFolded`** · `src/frontend/lib/findInPage.ts:53` · constant · ×1 files · ×12 uses

```ts
export const isFolded
```

<a id="interface-isInView"></a>

**`isInView`** · `src/frontend/lib/findInPage.ts:268-274` · function · ×1 files · ×2 uses

```ts
export function isInView(hit: Hit, clearTop = 0): boolean
```

Whether the reader sees the middle of `hit`. What lies above `clearTop` in the window is covered.

<a id="interface-isShown"></a>

**`isShown`** · `src/frontend/lib/findInPage.ts:109-111` · function · ×1 files · ×1 uses

```ts
export function isShown(element: Element): boolean
```

<a id="interface-neighbourArea"></a>

**`neighbourArea`** · `src/frontend/lib/findInPage.ts:92-102` · function · ×1 files · ×1 uses

```ts
export function neighbourArea(from: Element, direction: Direction, areas: readonly Element[]): Element | undefined
```

The nearest area in a direction, by the middles. Each area lies in one direction only, that of its longer way.

<a id="interface-registerFoldingColumn"></a>

**`registerFoldingColumn`** · `src/frontend/lib/findInPage.ts:63-66` · function · ×1 files · ×1 uses

```ts
export function registerFoldingColumn(element: Element, column: FoldingColumn): () => void
```

Has the folded turns of `element` searched until the returned function is called.

<a id="interface-revealHit"></a>

**`revealHit`** · `src/frontend/lib/findInPage.ts:320-350` · function · ×1 files · ×1 uses

```ts
export function revealHit(hit: Range, clearTop = 0): void
```

Centers `hit` in every scroll container and camera surface around it that does not show it. `clearTop` as in `isInView`.

<a id="interface-turnKeyOf"></a>

**`turnKeyOf`** · `src/frontend/lib/findInPage.ts:55-57` · function · ×1 files · ×3 uses

```ts
export function turnKeyOf(hit: Hit): string | undefined
```

<a id="interface-FoldedTurn"></a>

**`FoldedTurn`** · `src/frontend/lib/findInPage.ts:24-30` · interface · ×0 files · ×0 uses

```ts
export interface FoldedTurn
```

A turn of which the page shows nothing or only the head.
