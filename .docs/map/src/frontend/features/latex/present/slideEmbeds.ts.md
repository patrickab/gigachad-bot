# `src/frontend/features/latex/present/slideEmbeds.ts`

Finds the live web applets and videos a presentation PDF links to, and where on each slide they sit.

A PDF cannot hold running web content, so decks mark it through links: the link's rectangle says where the overlay goes and its address says what to show. The slide view draws what is found here over the page.

Consumes:
- Link annotations of the PDF as pdf.js reads them
- The built PDF's URL, whose `path` parameter locates the deck's project folder

Provides:
- Overlay boxes as fractions of the page from its top-left corner
- Playable addresses for deck videos, relative ones resolved against the project folder
- The key an embedded applet hands back, read from a `deck-key` message

Invariants:
- An applet is a link whose absolute address carries `embed=1`, a relative one does not count; a video is a link whose address ends in a known video extension and carries no such mark
- The PDF must lie one folder below the project folder (its build folder), or relative videos resolve wrongly

Facts:
- Video addresses are read from `unsafeUrl`, because pdf.js leaves `url` empty for relative addresses
- PDF coordinates grow upwards, so the vertical position is flipped
- The same address on consecutive pages becomes one frame, so an applet survives a slide's overlays instead of reloading
- A page whose annotations fail to load silently has no overlays

## Directory

- [`src/frontend/features/latex/present/`](../present.md)

## Imports

- [`src/frontend/components/content/pdf/pdfLayout.ts`](../../../components/content/pdf/pdfLayout.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../../hooks/useLoaded.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/latex/present/PresentationWindow.tsx`](PresentationWindow.tsx.md)
- [`src/frontend/features/latex/present/PresenterView.tsx`](PresenterView.tsx.md)
- [`src/frontend/features/latex/present/SlideView.tsx`](SlideView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`VideoSource`](#interface-VideoSource) | type | ×2 | ×2 | A deck video's playable address for the address its link names, null when it cannot be resolved. | `src/frontend/features/latex/present/slideEmbeds.ts:12` |
| [`SlideBox`](#interface-SlideBox) | type | ×1 | ×2 | A box on a slide in fractions of the page, from its top left corner. | `src/frontend/features/latex/present/slideEmbeds.ts:7` |
| [`deckFrames`](#interface-deckFrames) | function | ×1 | ×1 |  | `src/frontend/features/latex/present/slideEmbeds.ts:89-97` |
| [`deckKey`](#interface-deckKey) | function | ×1 | ×1 | The key an embedded applet hands back to the deck with `postMessage({ type: "deck-key", key })`, null for any other… | `src/frontend/features/latex/present/slideEmbeds.ts:123-127` |
| [`frameStep`](#interface-frameStep) | function | ×1 | ×3 | The index of the shown page among the frame's pages, -1 while none shows. | `src/frontend/features/latex/present/slideEmbeds.ts:100-102` |
| [`isVideoUrl`](#interface-isVideoUrl) | function | ×1 | ×1 |  | `src/frontend/features/latex/present/slideEmbeds.ts:48-50` |
| [`useDeckEmbeds`](#interface-useDeckEmbeds) | function | ×1 | ×1 | Every embed and video of the deck in page order, none without `pdf` or while they load. | `src/frontend/features/latex/present/slideEmbeds.ts:105-107` |
| [`videoSrcOf`](#interface-videoSrcOf) | function | ×1 | ×1 | Relative addresses resolve against the deck's project folder, as TeX itself finds them. | `src/frontend/features/latex/present/slideEmbeds.ts:73-82` |
| [`DeckEmbed`](#interface-DeckEmbed) | type | ×0 | ×0 |  | `src/frontend/features/latex/present/slideEmbeds.ts:84` |
| [`DeckFrame`](#interface-DeckFrame) | type | ×0 | ×0 | One live frame, shared by the consecutive pages (a slide's overlays) that link the same address. | `src/frontend/features/latex/present/slideEmbeds.ts:87` |
| [`SlideEmbed`](#interface-SlideEmbed) | type | ×0 | ×0 |  | `src/frontend/features/latex/present/slideEmbeds.ts:9` |
| [`slideEmbeds`](#interface-slideEmbeds) | function | ×0 | ×0 | The page's links whose address carries `embed=1`. | `src/frontend/features/latex/present/slideEmbeds.ts:39-44` |
| [`slideVideos`](#interface-slideVideos) | function | ×0 | ×0 | The page's links to video files, as hyperref's `\movie[externalviewer]` writes them: address as written, maybe relative. | `src/frontend/features/latex/present/slideEmbeds.ts:53-60` |

<a id="interface-VideoSource"></a>

**`VideoSource`** · `src/frontend/features/latex/present/slideEmbeds.ts:12` · type · ×2 files · ×2 uses

```ts
export type VideoSource
```

A deck video's playable address for the address its link names, null when it cannot be resolved.

<a id="interface-SlideBox"></a>

**`SlideBox`** · `src/frontend/features/latex/present/slideEmbeds.ts:7` · type · ×1 files · ×2 uses

```ts
export type SlideBox
```

A box on a slide in fractions of the page, from its top left corner.

<a id="interface-deckFrames"></a>

**`deckFrames`** · `src/frontend/features/latex/present/slideEmbeds.ts:89-97` · function · ×1 files · ×1 uses

```ts
export function deckFrames(embeds: DeckEmbed[]): DeckFrame[]
```

<a id="interface-deckKey"></a>

**`deckKey`** · `src/frontend/features/latex/present/slideEmbeds.ts:123-127` · function · ×1 files · ×1 uses

```ts
export function deckKey(message: unknown): string | null
```

The key an embedded applet hands back to the deck with `postMessage({ type: "deck-key", key })`, null for any other message.

<a id="interface-frameStep"></a>

**`frameStep`** · `src/frontend/features/latex/present/slideEmbeds.ts:100-102` · function · ×1 files · ×3 uses

```ts
export function frameStep(frame: DeckFrame, pageNumber: number): number
```

The index of the shown page among the frame's pages, -1 while none shows.

<a id="interface-isVideoUrl"></a>

**`isVideoUrl`** · `src/frontend/features/latex/present/slideEmbeds.ts:48-50` · function · ×1 files · ×1 uses

```ts
export function isVideoUrl(url: string): boolean
```

<a id="interface-useDeckEmbeds"></a>

**`useDeckEmbeds`** · `src/frontend/features/latex/present/slideEmbeds.ts:105-107` · function · ×1 files · ×1 uses

```ts
export function useDeckEmbeds(pdf: PdfDocument | undefined): DeckEmbed[]
```

Every embed and video of the deck in page order, none without `pdf` or while they load.

<a id="interface-videoSrcOf"></a>

**`videoSrcOf`** · `src/frontend/features/latex/present/slideEmbeds.ts:73-82` · function · ×1 files · ×1 uses

```ts
export function videoSrcOf(pdfUrl: string): VideoSource
```

Relative addresses resolve against the deck's project folder, as TeX itself finds them.

<a id="interface-DeckEmbed"></a>

**`DeckEmbed`** · `src/frontend/features/latex/present/slideEmbeds.ts:84` · type · ×0 files · ×0 uses

```ts
export type DeckEmbed
```

<a id="interface-DeckFrame"></a>

**`DeckFrame`** · `src/frontend/features/latex/present/slideEmbeds.ts:87` · type · ×0 files · ×0 uses

```ts
export type DeckFrame
```

One live frame, shared by the consecutive pages (a slide's overlays) that link the same address.

<a id="interface-SlideEmbed"></a>

**`SlideEmbed`** · `src/frontend/features/latex/present/slideEmbeds.ts:9` · type · ×0 files · ×0 uses

```ts
export type SlideEmbed
```

<a id="interface-slideEmbeds"></a>

**`slideEmbeds`** · `src/frontend/features/latex/present/slideEmbeds.ts:39-44` · function · ×0 files · ×0 uses

```ts
export function slideEmbeds(annotations: LinkAnnotation[], view: number[]): SlideEmbed[]
```

The page's links whose address carries `embed=1`.

<a id="interface-slideVideos"></a>

**`slideVideos`** · `src/frontend/features/latex/present/slideEmbeds.ts:53-60` · function · ×0 files · ×0 uses

```ts
export function slideVideos(annotations: LinkAnnotation[], view: number[]): SlideEmbed[]
```

The page's links to video files, as hyperref's `\movie[externalviewer]` writes them: address as written, maybe relative.
