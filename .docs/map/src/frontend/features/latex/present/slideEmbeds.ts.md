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
| [`VideoSource`](#interface-VideoSource) | type | ×2 | ×2 | A deck video's playable address for the address its link names, null when it cannot be resolved. | `src/frontend/features/latex/present/slideEmbeds.ts:13` |
| [`SlideBox`](#interface-SlideBox) | type | ×1 | ×2 | A box on a slide in fractions of the page, from its top left corner. | `src/frontend/features/latex/present/slideEmbeds.ts:7` |
| [`deckFrames`](#interface-deckFrames) | function | ×1 | ×1 | The deck's frames: every embed starts a frame, unless the page before has a frame with the same address, which it joins. | `src/frontend/features/latex/present/slideEmbeds.ts:94-102` |
| [`deckKey`](#interface-deckKey) | function | ×1 | ×1 | The key an embedded applet hands back to the deck with `postMessage({ type: "deck-key", key })`, null for any other… | `src/frontend/features/latex/present/slideEmbeds.ts:128-132` |
| [`frameStep`](#interface-frameStep) | function | ×1 | ×3 | Which of a frame's pages shows, its step, or -1 while its pages are off screen. | `src/frontend/features/latex/present/slideEmbeds.ts:105-107` |
| [`isVideoUrl`](#interface-isVideoUrl) | function | ×1 | ×1 | Whether a link's address names a video file. hyperref's `\movie[externalviewer]` places its still and links its clip… | `src/frontend/features/latex/present/slideEmbeds.ts:50-52` |
| [`useDeckEmbeds`](#interface-useDeckEmbeds) | function | ×1 | ×1 | Every live overlay of the deck in page order, none without `pdf` or while they load. | `src/frontend/features/latex/present/slideEmbeds.ts:110-112` |
| [`videoSrcOf`](#interface-videoSrcOf) | function | ×1 | ×1 | The deck's video source. A relative address resolves against the deck's project folder, the folder the build runs in,… | `src/frontend/features/latex/present/slideEmbeds.ts:75-84` |
| [`DeckEmbed`](#interface-DeckEmbed) | type | ×0 | ×0 | A deck's embeds with the page each one sits on. | `src/frontend/features/latex/present/slideEmbeds.ts:87` |
| [`DeckFrame`](#interface-DeckFrame) | type | ×0 | ×0 | One live frame of the deck. A link whose address repeats on consecutive pages, as on a slide's overlays, keeps one… | `src/frontend/features/latex/present/slideEmbeds.ts:91` |
| [`SlideEmbed`](#interface-SlideEmbed) | type | ×0 | ×0 | A live frame over part of a slide: its address and its box. | `src/frontend/features/latex/present/slideEmbeds.ts:10` |
| [`slideEmbeds`](#interface-slideEmbeds) | function | ×0 | ×0 | A page's embeds: its links whose address carries `embed=1`, each over the link's rectangle. | `src/frontend/features/latex/present/slideEmbeds.ts:40-45` |
| [`slideVideos`](#interface-slideVideos) | function | ×0 | ×0 | A page's video links: each over the link's rectangle, the `\movie` still under it, their address as written (relative… | `src/frontend/features/latex/present/slideEmbeds.ts:55-62` |

<a id="interface-VideoSource"></a>

**`VideoSource`** · `src/frontend/features/latex/present/slideEmbeds.ts:13` · type · ×2 files · ×2 uses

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

**`deckFrames`** · `src/frontend/features/latex/present/slideEmbeds.ts:94-102` · function · ×1 files · ×1 uses

```ts
export function deckFrames(embeds: DeckEmbed[]): DeckFrame[]
```

The deck's frames: every embed starts a frame, unless the page before has a frame with the same address, which it joins.

<a id="interface-deckKey"></a>

**`deckKey`** · `src/frontend/features/latex/present/slideEmbeds.ts:128-132` · function · ×1 files · ×1 uses

```ts
export function deckKey(message: unknown): string | null
```

The key an embedded applet hands back to the deck with `postMessage({ type: "deck-key", key })`, null for any other message.

<a id="interface-frameStep"></a>

**`frameStep`** · `src/frontend/features/latex/present/slideEmbeds.ts:105-107` · function · ×1 files · ×3 uses

```ts
export function frameStep(frame: DeckFrame, pageNumber: number): number
```

Which of a frame's pages shows, its step, or -1 while its pages are off screen.

<a id="interface-isVideoUrl"></a>

**`isVideoUrl`** · `src/frontend/features/latex/present/slideEmbeds.ts:50-52` · function · ×1 files · ×1 uses

```ts
export function isVideoUrl(url: string): boolean
```

Whether a link's address names a video file. hyperref's `\movie[externalviewer]` places its still and links its clip this way.

<a id="interface-useDeckEmbeds"></a>

**`useDeckEmbeds`** · `src/frontend/features/latex/present/slideEmbeds.ts:110-112` · function · ×1 files · ×1 uses

```ts
export function useDeckEmbeds(pdf: PdfDocument | undefined): DeckEmbed[]
```

Every live overlay of the deck in page order, none without `pdf` or while they load.

<a id="interface-videoSrcOf"></a>

**`videoSrcOf`** · `src/frontend/features/latex/present/slideEmbeds.ts:75-84` · function · ×1 files · ×1 uses

```ts
export function videoSrcOf(pdfUrl: string): VideoSource
```

The deck's video source. A relative address resolves against the deck's project folder, the folder the build runs in, as TeX itself finds it.

<a id="interface-DeckEmbed"></a>

**`DeckEmbed`** · `src/frontend/features/latex/present/slideEmbeds.ts:87` · type · ×0 files · ×0 uses

```ts
export type DeckEmbed
```

A deck's embeds with the page each one sits on.

<a id="interface-DeckFrame"></a>

**`DeckFrame`** · `src/frontend/features/latex/present/slideEmbeds.ts:91` · type · ×0 files · ×0 uses

```ts
export type DeckFrame
```

One live frame of the deck. A link whose address repeats on consecutive pages, as on a slide's overlays, keeps one frame
across them: `pages` are those pages in order, and the frame tells its applet which of them shows as its step.

<a id="interface-SlideEmbed"></a>

**`SlideEmbed`** · `src/frontend/features/latex/present/slideEmbeds.ts:10` · type · ×0 files · ×0 uses

```ts
export type SlideEmbed
```

A live frame over part of a slide: its address and its box.

<a id="interface-slideEmbeds"></a>

**`slideEmbeds`** · `src/frontend/features/latex/present/slideEmbeds.ts:40-45` · function · ×0 files · ×0 uses

```ts
export function slideEmbeds(annotations: LinkAnnotation[], view: number[]): SlideEmbed[]
```

A page's embeds: its links whose address carries `embed=1`, each over the link's rectangle.

<a id="interface-slideVideos"></a>

**`slideVideos`** · `src/frontend/features/latex/present/slideEmbeds.ts:55-62` · function · ×0 files · ×0 uses

```ts
export function slideVideos(annotations: LinkAnnotation[], view: number[]): SlideEmbed[]
```

A page's video links: each over the link's rectangle, the `\movie` still under it, their address as written (relative to the deck's folder).
