# `src/frontend/features/latex/present/slideEmbeds.ts`

?

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)

## Imported by

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](SlideView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deckFrames`](#interface-deckFrames) | function | ×1 | ×1 | The deck's frames: every embed starts a frame, unless the page before has a frame with the same address, which it joins. | `src/frontend/features/latex/present/slideEmbeds.ts:38-46` |
| [`deckKey`](#interface-deckKey) | function | ×1 | ×1 | The key an embedded applet hands back to the deck with `postMessage({ type: "deck-key", key })`, null for any other… | `src/frontend/features/latex/present/slideEmbeds.ts:70-74` |
| [`frameStep`](#interface-frameStep) | function | ×1 | ×3 | Which of a frame's pages shows, its step, or -1 while its pages are off screen. | `src/frontend/features/latex/present/slideEmbeds.ts:49-51` |
| [`useDeckEmbeds`](#interface-useDeckEmbeds) | function | ×1 | ×1 | Every embed of the deck in page order, none without `pdf` or while they load. | `src/frontend/features/latex/present/slideEmbeds.ts:54-56` |
| [`DeckEmbed`](#interface-DeckEmbed) | type | ×0 | ×0 | A deck's embeds with the page each one sits on. | `src/frontend/features/latex/present/slideEmbeds.ts:31` |
| [`DeckFrame`](#interface-DeckFrame) | type | ×0 | ×0 | One live frame of the deck. A link whose address repeats on consecutive pages, as on a slide's overlays, keeps one… | `src/frontend/features/latex/present/slideEmbeds.ts:35` |
| [`SlideEmbed`](#interface-SlideEmbed) | type | ×0 | ×0 | A live frame over part of a slide: its address and its box in fractions of the page. | `src/frontend/features/latex/present/slideEmbeds.ts:5` |
| [`slideEmbeds`](#interface-slideEmbeds) | function | ×0 | ×0 | A page's embeds: its links whose address carries `embed=1`, each over the link's rectangle. `view` is the page box… | `src/frontend/features/latex/present/slideEmbeds.ts:19-28` |

<a id="interface-deckFrames"></a>

**`deckFrames`** · `src/frontend/features/latex/present/slideEmbeds.ts:38-46` · function · ×1 files · ×1 uses

```ts
export function deckFrames(embeds: DeckEmbed[]): DeckFrame[]
```

The deck's frames: every embed starts a frame, unless the page before has a frame with the same address, which it joins.

<a id="interface-deckKey"></a>

**`deckKey`** · `src/frontend/features/latex/present/slideEmbeds.ts:70-74` · function · ×1 files · ×1 uses

```ts
export function deckKey(message: unknown): string | null
```

The key an embedded applet hands back to the deck with `postMessage({ type: "deck-key", key })`, null for any other message.

<a id="interface-frameStep"></a>

**`frameStep`** · `src/frontend/features/latex/present/slideEmbeds.ts:49-51` · function · ×1 files · ×3 uses

```ts
export function frameStep(frame: DeckFrame, pageNumber: number): number
```

Which of a frame's pages shows, its step, or -1 while its pages are off screen.

<a id="interface-useDeckEmbeds"></a>

**`useDeckEmbeds`** · `src/frontend/features/latex/present/slideEmbeds.ts:54-56` · function · ×1 files · ×1 uses

```ts
export function useDeckEmbeds(pdf: PdfDocument | undefined): DeckEmbed[]
```

Every embed of the deck in page order, none without `pdf` or while they load.

<a id="interface-DeckEmbed"></a>

**`DeckEmbed`** · `src/frontend/features/latex/present/slideEmbeds.ts:31` · type · ×0 files · ×0 uses

```ts
export type DeckEmbed
```

A deck's embeds with the page each one sits on.

<a id="interface-DeckFrame"></a>

**`DeckFrame`** · `src/frontend/features/latex/present/slideEmbeds.ts:35` · type · ×0 files · ×0 uses

```ts
export type DeckFrame
```

One live frame of the deck. A link whose address repeats on consecutive pages, as on a slide's overlays, keeps one frame
across them: `pages` are those pages in order, and the frame tells its applet which of them shows as its step.

<a id="interface-SlideEmbed"></a>

**`SlideEmbed`** · `src/frontend/features/latex/present/slideEmbeds.ts:5` · type · ×0 files · ×0 uses

```ts
export type SlideEmbed
```

A live frame over part of a slide: its address and its box in fractions of the page.

<a id="interface-slideEmbeds"></a>

**`slideEmbeds`** · `src/frontend/features/latex/present/slideEmbeds.ts:19-28` · function · ×0 files · ×0 uses

```ts
export function slideEmbeds(annotations: LinkAnnotation[], view: number[]): SlideEmbed[]
```

A page's embeds: its links whose address carries `embed=1`, each over the link's rectangle. `view` is the page box `[x0, y0, x1, y1]` in PDF points, y upwards.
