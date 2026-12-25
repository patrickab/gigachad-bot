# `src/frontend/components/content`

Shared viewers for content anywhere in the app: markdown, PDFs, untrusted HTML, charts and a small assistant chat.

Chats, documents, canvases, the phone UI and plugins show the same kinds of content, much of it written by models. These components give each kind one look and behaviour, and keep the hard parts in one place: isolating foreign HTML from the user's session, loading heavy PDF and chart libraries only when needed, and replacing a missing file with a clear notice.

Most components work on their own; markdown and PDF are assembled from parts. The markdown component (`LaTeXMarkdown.tsx`) cleans and draws text with the helpers in `markdown/`, and when its host accepts changes it hands back the whole source with each edit applied. The PDF viewer (`PdfViewer.tsx`), which most surfaces load on demand through `LazyPdfViewer.tsx`, uses `pdf/` to draw just the pages near the visible area. When its host names the document with a stable key, it loads a rebuilt version, which comes under a new address, hidden until the pages near the visible area have drawn or failed to; a rebuilt document that cannot be loaded replaces the shown one with its error. Without that key a new address starts over. A view can also plug in passage comments (`PassageComments.tsx`): the user selects text and comments on it or asks about it, and the view decides what happens with either.

## Boundaries

- Depends on shared UI, contexts, hooks, libraries and the chat-ui package, not on `src/frontend/features`, which build on it
- Code that is not itself loaded on demand imports the PDF viewer and page preview through `LazyPdfViewer.tsx`; a static import pulls the PDF libraries into its server bundle
- An HTML document from an agent or a plugin that the app shows from its text goes through `HtmlFrame.tsx`, whose sandbox must not allow same-origin access; raw HTML inside markdown is sanitized instead

## Where to change

- Change how markdown is drawn or edited in place: `src/frontend/components/content/LaTeXMarkdown.tsx`, `src/frontend/components/content/markdown`
- Change PDF scrolling, zooming or the swap to a rebuilt file: `src/frontend/components/content/PdfViewer.tsx`, `src/frontend/components/content/pdf`
- Change what agent-written or plugin HTML may do or load: `src/frontend/components/content/HtmlFrame.tsx`
- Change which chart styles a model may override: `src/frontend/components/content/plotTheme.ts`
- Change how the small assistants show a failed reply: `src/frontend/components/content/AssistantChat.tsx`

## Parent

- [`src/frontend/components/`](../components.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`markdown/`](content/markdown.md)                      | Styles, rendering rules, copying and in-place editing for markdown shown in the app. |
| [`pdf/`](content/pdf.md)                                | Building blocks of the app's PDF viewer: drawing pages, zooming, theme tinting, finding words, and a small preview. |
| [`AssistantChat.tsx`](content/AssistantChat.tsx.md)     | Reusable small assistant chat: streams model replies and shows the message list with a composer. |
| [`HtmlFrame.tsx`](content/HtmlFrame.tsx.md)             | Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs. |
| [`LaTeXMarkdown.tsx`](content/LaTeXMarkdown.tsx.md)     | The app's markdown component: renders text with math, code and diagrams, and optionally lets the user edit it. |
| [`LazyPdfViewer.tsx`](content/LazyPdfViewer.tsx.md)     | Loads the PDF viewer and the PDF page preview on demand, in the browser only. |
| [`MissingFile.tsx`](content/MissingFile.tsx.md)         | The shared "File missing" placeholder, with image and video elements that fall back to it. |
| [`PassageComments.tsx`](content/PassageComments.tsx.md) | Point and comment: select a passage in any rendered content, then ask about it or comment on it. The one primitive for… |
| [`PdfViewer.tsx`](content/PdfViewer.tsx.md)             | The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF. |
| [`PlotElement.tsx`](content/PlotElement.tsx.md)         | Shows an interactive Plotly chart from an agent, a notebook or a saved figure, with zoom, fullscreen and PNG download. |
| [`plotTheme.ts`](content/plotTheme.ts.md)               | Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme. |

## Imports from

- [`src/frontend/components/ui/`](ui.md)
- [`src/frontend/components/ui/composerEditor/`](ui/composerEditor.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/components/ui/composerEditor/`](ui/composerEditor.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/messages/`](../features/chat/messages.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/conversation/preview/`](../features/conversation/preview.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory-panel/`](../features/factory-panel.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/latex/present/`](../features/latex/present.md)
- [`src/frontend/features/mobile/canvas/`](../features/mobile/canvas.md)
- [`src/frontend/features/mobile/factory/`](../features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](../features/mobile/files.md)
- [`src/frontend/features/mobile/thread/`](../features/mobile/thread.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/plugins/`](../features/plugins.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LaTeXMarkdown`](content/LaTeXMarkdown.tsx.md#interface-LaTeXMarkdown) | constant | ×39 | ×64 | Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. | `src/frontend/components/content/LaTeXMarkdown.tsx:288` |
| [`FileLinks`](content/LaTeXMarkdown.tsx.md#interface-FileLinks) | interface | ×9 | ×17 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/LaTeXMarkdown.tsx:98-102` |
| [`PlotElement`](content/PlotElement.tsx.md#interface-PlotElement) | constant | ×8 | ×9 | Renders a figure the `sandbox_plot` tool produced. Theme values remain defaults the model can override; dimensions and… | `src/frontend/components/content/PlotElement.tsx:83-219` |
| [`FileImage`](content/MissingFile.tsx.md#interface-FileImage) | function | ×5 | ×5 | An `&lt;img>` that shows `MissingFile` once its source fails to load. | `src/frontend/components/content/MissingFile.tsx:52-57` |
| [`HtmlFrame`](content/HtmlFrame.tsx.md#interface-HtmlFrame) | function | ×4 | ×4 |  | `src/frontend/components/content/HtmlFrame.tsx:95-136` |
| [`LazyPdfViewer`](content/LazyPdfViewer.tsx.md#interface-LazyPdfViewer) | constant | ×4 | ×4 | The single lazy entry point into PdfViewer and PdfPages. It lives in its own module on purpose: a dynamic import is… | `src/frontend/components/content/LazyPdfViewer.tsx:10-13` |
| [`PdfDocument`](content/pdf/pdfLayout.ts.md#interface-PdfDocument) | type | ×4 | ×7 |  | `src/frontend/components/content/pdf/pdfLayout.ts:3` |
| [`MissingFile`](content/MissingFile.tsx.md#interface-MissingFile) | function | ×3 | ×3 | Says that the file `name` is missing, in place of its content. | `src/frontend/components/content/MissingFile.tsx:16-27` |
| [`useLoadFailure`](content/MissingFile.tsx.md#interface-useLoadFailure) | function | ×3 | ×3 | Whether loading `source` failed, as reported through `onError`. | `src/frontend/components/content/MissingFile.tsx:35-41` |
| [`AssistantChat`](content/AssistantChat.tsx.md#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed… | `src/frontend/components/content/AssistantChat.tsx:147-205` |
| [`FileVideo`](content/MissingFile.tsx.md#interface-FileVideo) | function | ×2 | ×2 | A `&lt;video>` that shows `MissingFile` once its source fails to load. | `src/frontend/components/content/MissingFile.tsx:60-64` |
| [`PassageComments`](content/PassageComments.tsx.md#interface-PassageComments) | function | ×2 | ×2 | The bubble at a selected passage and the card it opens: Enter comments, Ctrl+Enter asks. Remount it (`key`) for another… | `src/frontend/components/content/PassageComments.tsx:49-56` |
| [`PdfPageBox`](content/PdfViewer.tsx.md#interface-PdfPageBox) | type | ×2 | ×2 | Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last. | `src/frontend/components/content/PdfViewer.tsx:37` |
| [`PdfReveal`](content/PdfViewer.tsx.md#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of… | `src/frontend/components/content/PdfViewer.tsx:40` |
| [`PdfWord`](content/pdf/pdfText.ts.md#interface-PdfWord) | type | ×2 | ×2 | The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it… | `src/frontend/components/content/pdf/pdfText.ts:13` |
| [`RENDER_WIDTH`](content/pdf/pdfLayout.ts.md#interface-RENDER_WIDTH) | constant | ×2 | ×2 | Max render width in px, and vertical gap between pages in px. | `src/frontend/components/content/pdf/pdfLayout.ts:7` |
| [`SendStopButton`](content/AssistantChat.tsx.md#interface-SendStopButton) | function | ×2 | ×2 | Stop button while streaming, otherwise the send button. | `src/frontend/components/content/AssistantChat.tsx:126-144` |
| [`frameFontSize`](content/MissingFile.tsx.md#interface-frameFontSize) | function | ×2 | ×2 | `fontSize` for a frame `width` canvas units wide: it scales with the frame, so it reads at any zoom that shows the… | `src/frontend/components/content/MissingFile.tsx:30-32` |
| [`passageMessage`](content/PassageComments.tsx.md#interface-passageMessage) | function | ×2 | ×3 | `note` with the passage it is about, as sent to an agent. | `src/frontend/components/content/PassageComments.tsx:31-34` |
| [`useAssistantChat`](content/AssistantChat.tsx.md#interface-useAssistantChat) | function | ×2 | ×2 | Stateless-backend chat: the whole history and `systemPrompt` go with every turn. | `src/frontend/components/content/AssistantChat.tsx:75-102` |
| [`useOneShotStream`](content/AssistantChat.tsx.md#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`,… | `src/frontend/components/content/AssistantChat.tsx:105-123` |
| [`LazyPdfPages`](content/LazyPdfViewer.tsx.md#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:15-18` |
| [`Outline`](content/markdown/Outline.tsx.md#interface-Outline) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/Outline.tsx:30-57` |
| [`PAGE_GAP`](content/pdf/pdfLayout.ts.md#interface-PAGE_GAP) | constant | ×1 | ×1 |  | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`PAGE_SIDE_GAP`](content/pdf/pdfLayout.ts.md#interface-PAGE_SIDE_GAP) | constant | ×1 | ×1 | Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays… | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PDF_OPTIONS`](content/pdf/pdfjsWorker.ts.md#interface-PDF_OPTIONS) | constant | ×1 | ×1 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:8` |
| [`Passage`](content/PassageComments.tsx.md#interface-Passage) | interface | ×1 | ×1 |  | `src/frontend/components/content/PassageComments.tsx:16-23` |
| [`PdfViewer`](content/PdfViewer.tsx.md#interface-PdfViewer) | function | ×1 | ×2 | PDF viewer with zoom and page tracking. | `src/frontend/components/content/PdfViewer.tsx:76-464` |
| [`followAnchorLink`](content/markdown/anchors.ts.md#interface-followAnchorLink) | function | ×1 | ×1 | Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the… | `src/frontend/components/content/markdown/anchors.ts:55-63` |
| [`readPageAspects`](content/pdf/pdfLayout.ts.md#interface-readPageAspects) | function | ×1 | ×1 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:13-22` |
| [`selectionToMarkdown`](content/markdown/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×1 | ×1 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` |
| [`singleDollarEnd`](content/markdown/math.ts.md#interface-singleDollarEnd) | function | ×1 | ×1 | Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. | `src/frontend/components/content/markdown/math.ts:51-60` |

**`LaTeXMarkdown`** · `src/frontend/components/content/LaTeXMarkdown.tsx:288` · constant · ×39 files · ×64 uses

```tsx
export const LaTeXMarkdown
```

Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`.

**`FileLinks`** · `src/frontend/components/content/LaTeXMarkdown.tsx:98-102` · interface · ×9 files · ×17 uses

```tsx
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:83-219` · constant · ×8 files · ×9 uses

```tsx
export const PlotElement
```

Renders a figure the `sandbox_plot` tool produced. Theme values remain defaults the model can
 override; dimensions and hover behavior are controlled by the chat host. Memoized: canvas
 pan/zoom re-renders its host every frame while the figure stays the same object.

**`FileImage`** · `src/frontend/components/content/MissingFile.tsx:52-57` · function · ×5 files · ×5 uses

```tsx
export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">)
```

An `<img>` that shows `MissingFile` once its source fails to load.

**`HtmlFrame`** · `src/frontend/components/content/HtmlFrame.tsx:95-136` · function · ×4 files · ×4 uses

```tsx
export function HtmlFrame({ html, title, maxHeightPx = DEFAULT_MAX_HEIGHT_PX, isFilling = false, bridge, onScriptError }: HtmlFrameProps)
```

**`LazyPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:10-13` · constant · ×4 files · ×4 uses

```tsx
export const LazyPdfViewer
```

The single lazy entry point into PdfViewer and PdfPages. It lives in its own
module on purpose: a dynamic import is only code-split and client-only while
nothing static pulls the target module in, so re-exporting this from
PdfViewer.tsx itself would drag react-pdf and pdf.js into every importer's
server bundle.

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:3` · type · ×4 files · ×7 uses

```ts
export type PdfDocument
```

**`MissingFile`** · `src/frontend/components/content/MissingFile.tsx:16-27` · function · ×3 files · ×3 uses

```tsx
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string })
```

Says that the file `name` is missing, in place of its content.

- Sized in em: `fontSize` (px) scales it as a whole, e.g. in canvas units
- Phrasing content only, markdown shows it inside a paragraph

**`useLoadFailure`** · `src/frontend/components/content/MissingFile.tsx:35-41` · function · ×3 files · ×3 uses

```tsx
export function useLoadFailure(source: string | undefined)
```

Whether loading `source` failed, as reported through `onError`.

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:147-205` · function · ×2 files · ×2 uses

```tsx
export function AssistantChat({ chat, inputLabel, placeholder = "Message", disabled = false, surfaceClassName = "bg-surface", renderActions }: {
  chat: AssistantChatState
  inputLabel: string
  placeholder?: string
  disabled?: boolean
  surfaceClassName?: string
  renderActions?: (content: string) => ReactNode
})
```

Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed ones. `surfaceClassName` lifts user messages off their host.

**`FileVideo`** · `src/frontend/components/content/MissingFile.tsx:60-64` · function · ×2 files · ×2 uses

```tsx
export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">)
```

A `<video>` that shows `MissingFile` once its source fails to load.

**`PassageComments`** · `src/frontend/components/content/PassageComments.tsx:49-56` · function · ×2 files · ×2 uses

```tsx
export function PassageComments({ root, read, onComment, onAsk }: PassageCommentsProps)
```

The bubble at a selected passage and the card it opens: Enter comments, Ctrl+Enter asks. Remount it (`key`) for another content.

**`PdfPageBox`** · `src/frontend/components/content/PdfViewer.tsx:37` · type · ×2 files · ×2 uses

```tsx
export type PdfPageBox
```

Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last.

**`PdfReveal`** · `src/frontend/components/content/PdfViewer.tsx:40` · type · ×2 files · ×2 uses

```tsx
export type PdfReveal
```

A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of the page holding one of `words`. A new `key` reveals it again.

**`PdfWord`** · `src/frontend/components/content/pdf/pdfText.ts:13` · type · ×2 files · ×2 uses

```ts
export type PdfWord
```

The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it and its 0-based `occurrence` among the equal words of its rendered line.

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:7` · constant · ×2 files · ×2 uses

```ts
export const RENDER_WIDTH
```

Max render width in px, and vertical gap between pages in px.

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:126-144` · function · ×2 files · ×2 uses

```tsx
export function SendStopButton({ isStreaming, onStop, onSend, disabled, sendLabel = "Send to assistant", className, iconClassName }: {
  isStreaming: boolean
  onStop: () => void
  onSend: () => void
  disabled: boolean
  sendLabel?: string
  className: string
  iconClassName: string
})
```

Stop button while streaming, otherwise the send button.

**`frameFontSize`** · `src/frontend/components/content/MissingFile.tsx:30-32` · function · ×2 files · ×2 uses

```tsx
export function frameFontSize(width: number): number
```

`fontSize` for a frame `width` canvas units wide: it scales with the frame, so it reads at any zoom that shows the frame whole.

**`passageMessage`** · `src/frontend/components/content/PassageComments.tsx:31-34` · function · ×2 files · ×3 uses

```tsx
export function passageMessage({ text, source }: Passage, note: string): string
```

`note` with the passage it is about, as sent to an agent.

- The note leads: lists show a message by its start
- Except a note that starts with `/` or `!`: leading the message, it would run as a command, `!` once the message is taken back into the draft

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:75-102` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

Stateless-backend chat: the whole history and `systemPrompt` go with every turn.

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:105-123` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string, { appendErrors }: { appendErrors: boolean })
```

One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`, otherwise `error`.

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:15-18` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:30-57` · function · ×1 files · ×1 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×1 files · ×1 uses

```ts
export const PAGE_GAP
```

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×1 files · ×1 uses

```ts
export const PAGE_SIDE_GAP
```

Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays centered

**`PDF_OPTIONS`** · `src/frontend/components/content/pdf/pdfjsWorker.ts:8` · constant · ×1 files · ×1 uses

```ts
export const PDF_OPTIONS
```

`options` of every react-pdf `Document`: one object, since a changed identity reloads the document.

**`Passage`** · `src/frontend/components/content/PassageComments.tsx:16-23` · interface · ×1 files · ×1 uses

```tsx
export interface Passage
```

**`PdfViewer`** · `src/frontend/components/content/PdfViewer.tsx:76-464` · function · ×1 files · ×2 uses

```tsx
export function PdfViewer({
  url,
  onPageAspect,
  initialPage = 1,
  onPageChange,
  topInset = 0,
  renderPageOverlay,
  onScrollerChange,
  documentKey,
  onPageRendered,
  pageBox,
  onPageDoubleClick,
  reveal,
}: {
  url: string
  onPageAspect?: (ratio: number) => void
  initialPage?: number
  onPageChange?: (page: number) => void
  topInset?: number
  renderPageOverlay?: (page: number, pageWidth: number, pageCount: number) => ReactNode
  onScrollerChange?: (scroller: HTMLDivElement | null) => void
  documentKey?: string
  onPageRendered?: (url: string) => void
  pageBox?: PdfPageBox
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  reveal?: PdfReveal
})
```

PDF viewer with zoom and page tracking.

- `topInset` px of the viewer sit under a floating bar: pages start below it and scroll on underneath
- `renderPageOverlay` draws over each page, unclipped, given the page's rendered width in px and the document's page count
- `onScrollerChange` hands out the scrolling element, e.g. for pointer input over the pages
- Controls show only while the pointer is near them
- `documentKey` names the document apart from its `url`: a new `url` under the same key loads behind the shown pages and swaps in once its pages near the viewport have drawn, keeping zoom and scroll position, while a new key starts over
- `onPageRendered` gets the shown url each time one of its pages finished drawing, or failed to, and when a new url swaps in
- `pageBox` sets the page width and the space around the pages, e.g. to line them up with a neighboring pane
- `onPageDoubleClick` gets the double-clicked page, the spot on it in PDF points from its top-left corner at any zoom, and the word the double-click selected there, else the page's word nearest the spot (empty when none is near), with the clicked character's offset in it and its occurrence on its rendered line
- `reveal` scrolls its spot to a third of the scroller's height once the document has laid out and marks it briefly, a new `key` repeats it
- Only pages near the viewport hold a canvas, the rest are sized placeholders

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:55-63` · function · ×1 files · ×1 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the root around it.

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:13-22` · function · ×1 files · ×1 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

**`selectionToMarkdown`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` · function · ×1 files · ×1 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

**`singleDollarEnd`** · `src/frontend/components/content/markdown/math.ts:51-60` · function · ×1 files · ×1 uses

```ts
export function singleDollarEnd(text: string, open: number): number
```

Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar.
