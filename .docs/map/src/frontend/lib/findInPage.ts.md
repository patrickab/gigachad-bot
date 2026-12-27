# `src/frontend/lib/findInPage.ts`

Finds text in what the page shows, for the find bar (components/ui/FindBar).

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imported by

- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/components/ui/FindBar.tsx`](../components/ui/FindBar.tsx.md)
- [`src/frontend/features/conversation/ConversationColumn.tsx`](../features/conversation/ConversationColumn.tsx.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../hooks/useCameraGestures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAMERA_REVEAL_EVENT`](#interface-CAMERA_REVEAL_EVENT) | constant | ×2 | ×2 | Sent by `revealHit` to whatever clips a hit without scrolling, which may be a surface with a camera of its own. Such a… | `src/frontend/lib/findInPage.ts:18` |
| [`FoldedHit`](#interface-FoldedHit) | interface | ×1 | ×3 | The `ordinal`-th hit in the text of a folded turn. | `src/frontend/lib/findInPage.ts:42-49` |
| [`FoldingColumn`](#interface-FoldingColumn) | interface | ×1 | ×1 | A column of turns, each in an element with its key as `data-turn-key`. | `src/frontend/lib/findInPage.ts:34-39` |
| [`Hit`](#interface-Hit) | type | ×1 | ×10 |  | `src/frontend/lib/findInPage.ts:51` |
| [`MAX_HITS`](#interface-MAX_HITS) | constant | ×1 | ×2 | More hits than anyone steps through; a one-letter query on a long page stays fast. | `src/frontend/lib/findInPage.ts:9` |
| [`REVEAL_EVENT`](#interface-REVEAL_EVENT) | constant | ×1 | ×1 | Sent to a scroll container right before `revealHit` moves it for the reader: one that follows its end stops doing so. | `src/frontend/lib/findInPage.ts:12` |
| [`findInPage`](#interface-findInPage) | function | ×1 | ×4 | The shown places of `query` in document order: the `MAX_HITS` around the text on screen when there are more. | `src/frontend/lib/findInPage.ts:116-193` |
| [`firstHitInView`](#interface-firstHitInView) | function | ×1 | ×2 | Where a new search starts: the first hit on screen, in the content, else in a collapsed card, else in a sidebar. | `src/frontend/lib/findInPage.ts:204-206` |
| [`isFolded`](#interface-isFolded) | constant | ×1 | ×12 |  | `src/frontend/lib/findInPage.ts:53` |
| [`isShown`](#interface-isShown) | function | ×1 | ×1 |  | `src/frontend/lib/findInPage.ts:74-76` |
| [`registerFoldingColumn`](#interface-registerFoldingColumn) | function | ×1 | ×1 | Has the folded turns of `element` searched; returns the end of it. | `src/frontend/lib/findInPage.ts:64-67` |
| [`revealHit`](#interface-revealHit) | function | ×1 | ×1 | Center `hit` in every scroll container and camera surface around it that does not show it. What lies above `clearTop`… | `src/frontend/lib/findInPage.ts:257-288` |
| [`turnKeyOf`](#interface-turnKeyOf) | function | ×1 | ×3 | The key of the turn `hit` is in, undefined outside of every column. | `src/frontend/lib/findInPage.ts:56-58` |
| [`FoldedTurn`](#interface-FoldedTurn) | interface | ×0 | ×0 | A turn whose text the page does not show, or shows the head of only. | `src/frontend/lib/findInPage.ts:25-31` |

<a id="interface-CAMERA_REVEAL_EVENT"></a>

**`CAMERA_REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:18` · constant · ×2 files · ×2 uses

```ts
export const CAMERA_REVEAL_EVENT
```

Sent by `revealHit` to whatever clips a hit without scrolling, which may be a surface with a camera of its own.
Such a surface calls `preventDefault` and glides by `detail`, in screen px; zero, for a hit in view, ends a glide to a former hit.

<a id="interface-FoldedHit"></a>

**`FoldedHit`** · `src/frontend/lib/findInPage.ts:42-49` · interface · ×1 files · ×3 uses

```ts
export interface FoldedHit
```

The `ordinal`-th hit in the text of a folded turn.

<a id="interface-FoldingColumn"></a>

**`FoldingColumn`** · `src/frontend/lib/findInPage.ts:34-39` · interface · ×1 files · ×1 uses

```ts
export interface FoldingColumn
```

A column of turns, each in an element with its key as `data-turn-key`.

<a id="interface-Hit"></a>

**`Hit`** · `src/frontend/lib/findInPage.ts:51` · type · ×1 files · ×10 uses

```ts
export type Hit
```

<a id="interface-MAX_HITS"></a>

**`MAX_HITS`** · `src/frontend/lib/findInPage.ts:9` · constant · ×1 files · ×2 uses

```ts
export const MAX_HITS
```

More hits than anyone steps through; a one-letter query on a long page stays fast.

<a id="interface-REVEAL_EVENT"></a>

**`REVEAL_EVENT`** · `src/frontend/lib/findInPage.ts:12` · constant · ×1 files · ×1 uses

```ts
export const REVEAL_EVENT
```

Sent to a scroll container right before `revealHit` moves it for the reader: one that follows its end stops doing so.

<a id="interface-findInPage"></a>

**`findInPage`** · `src/frontend/lib/findInPage.ts:116-193` · function · ×1 files · ×4 uses

```ts
export function findInPage(query: string, root: Element = searchRoot()): Hit[]
```

The shown places of `query` in document order: the `MAX_HITS` around the text on screen when there are more.

<a id="interface-firstHitInView"></a>

**`firstHitInView`** · `src/frontend/lib/findInPage.ts:204-206` · function · ×1 files · ×2 uses

```ts
export function firstHitInView(hits: readonly Hit[]): number
```

Where a new search starts: the first hit on screen, in the content, else in a collapsed card, else in a sidebar.

<a id="interface-isFolded"></a>

**`isFolded`** · `src/frontend/lib/findInPage.ts:53` · constant · ×1 files · ×12 uses

```ts
export const isFolded
```

<a id="interface-isShown"></a>

**`isShown`** · `src/frontend/lib/findInPage.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function isShown(element: Element): boolean
```

<a id="interface-registerFoldingColumn"></a>

**`registerFoldingColumn`** · `src/frontend/lib/findInPage.ts:64-67` · function · ×1 files · ×1 uses

```ts
export function registerFoldingColumn(element: Element, column: FoldingColumn): () => void
```

Has the folded turns of `element` searched; returns the end of it.

<a id="interface-revealHit"></a>

**`revealHit`** · `src/frontend/lib/findInPage.ts:257-288` · function · ×1 files · ×1 uses

```ts
export function revealHit(hit: Range, clearTop = 0): void
```

Center `hit` in every scroll container and camera surface around it that does not show it.
What lies above `clearTop` in the window is covered, by the find bar, and counts as not shown.
Scrolling is instant, so quick steps never race; a camera glides, and a next reveal takes over from where it is.

<a id="interface-turnKeyOf"></a>

**`turnKeyOf`** · `src/frontend/lib/findInPage.ts:56-58` · function · ×1 files · ×3 uses

```ts
export function turnKeyOf(hit: Hit): string | undefined
```

The key of the turn `hit` is in, undefined outside of every column.

<a id="interface-FoldedTurn"></a>

**`FoldedTurn`** · `src/frontend/lib/findInPage.ts:25-31` · interface · ×0 files · ×0 uses

```ts
export interface FoldedTurn
```

A turn whose text the page does not show, or shows the head of only.
