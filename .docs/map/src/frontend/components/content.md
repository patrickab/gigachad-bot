# `src/frontend/components/content`

Shared viewers for content anywhere in the app: markdown, PDFs, untrusted HTML, charts and a small assistant chat.

Chats, documents, canvases, the phone UI and plugins show the same kinds of content, much of it written by models. These components give each kind one look and behaviour, and keep the hard parts in one place: isolating foreign HTML from the user's session, loading heavy PDF, chart and markdown libraries only when needed, and replacing a missing file with a clear notice.

Most components work on their own; markdown and PDF are assembled from parts. The markdown component (`LaTeXMarkdown.tsx`) draws with the renderer in `markdown/`, which it loads on first use, and when its host accepts changes hands back the whole source with each edit applied. The PDF viewer (`PdfViewer.tsx`), which most surfaces load on demand through `LazyPdfViewer.tsx` and a host that knows a PDF is coming can load ahead, uses `pdf/` to draw just the pages near the visible area. When its host names the document with a stable key, it loads a rebuilt version, which comes under a new address, hidden until the pages near the visible area have drawn or failed to; a rebuilt document that cannot be loaded replaces the shown one with its error. Without that key a new address starts over. A view can also plug in passage comments (`passages/`): the user selects text and comments on it or asks about it, and comments wait until they are sent to an agent as one message. Plots and diagrams that a chat or thread produced offer Copy and Save as a document (`VisualActions.tsx`), and a copy that fails is shown as failed. A running preview of an app is framed from its address by `AppPreviewFrame.tsx`, which the factory and agent-thread views use.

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
| [`passages/`](content/passages.md)                      | Lets users ask about or comment on text selected in shown content, and sends the comments to an agent. |
| [`pdf/`](content/pdf.md)                                | Building blocks of the app's PDF viewer: drawing pages, zooming, theme tinting, finding words, and a small preview. |
| [`AppPreviewFrame.tsx`](content/AppPreviewFrame.tsx.md) | Sandboxed frame that shows a running preview of an app inside a column. |
| [`AssistantChat.tsx`](content/AssistantChat.tsx.md)     | Reusable small assistant chat: streams model replies and shows the message list with a composer. |
| [`HtmlFrame.tsx`](content/HtmlFrame.tsx.md)             | Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs. |
| [`LaTeXMarkdown.tsx`](content/LaTeXMarkdown.tsx.md)     | The app's markdown component: every surface renders markdown through it, loading the real renderer on first use. |
| [`LazyPdfViewer.tsx`](content/LazyPdfViewer.tsx.md)     | Loads the PDF viewer and the PDF page preview on demand, in the browser only. |
| [`MarkdownBlock.tsx`](content/MarkdownBlock.tsx.md)     | Markdown shown as its source, in the code block of the chat. |
| [`MissingFile.tsx`](content/MissingFile.tsx.md)         | The shared "File missing" placeholder, with image and video elements that fall back to it. |
| [`PdfViewer.tsx`](content/PdfViewer.tsx.md)             | The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF. |
| [`PlotDraft.tsx`](content/PlotDraft.tsx.md)             | Small image of a plot draft as the model saw it; a click opens it in full in a new tab. |
| [`PlotElement.tsx`](content/PlotElement.tsx.md)         | Shows a Plotly chart from an agent, notebook or saved figure, with zoom, fullscreen, copy, save and download. |
| [`VisualActions.tsx`](content/VisualActions.tsx.md)     | The Copy and Save buttons of a plot or diagram that a chat or agent thread produced. |
| [`WholeOutput.tsx`](content/WholeOutput.tsx.md)         | Fetches the full text of a shortened tool output and hands it to what displays it. |
| [`plotTheme.ts`](content/plotTheme.ts.md)               | Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme. |
| [`visualFiles.ts`](content/visualFiles.ts.md)           | Tells saved plots and diagrams from other documents by their file name ending. |

## Imports from

- [`src/frontend/components/diagram/`](diagram.md)
- [`src/frontend/components/ui/`](ui.md)
- [`src/frontend/components/ui/composerEditor/`](ui/composerEditor.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/theme/`](../lib/theme.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/components/diagram/`](diagram.md)
- [`src/frontend/components/ui/composerEditor/`](ui/composerEditor.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/messages/`](../features/chat/messages.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/conversation/composer/`](../features/conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](../features/conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](../features/conversation/tools.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/latex/present/`](../features/latex/present.md)
- [`src/frontend/features/mobile/canvas/`](../features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](../features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](../features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](../features/mobile/files.md)
- [`src/frontend/features/mobile/thread/`](../features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](../features/mobile/workbench.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/findings/`](../features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
- [`src/frontend/features/plugins/`](../features/plugins.md)
- [`src/frontend/features/schedules/`](../features/schedules.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../features/zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LaTeXMarkdown`](content/LaTeXMarkdown.tsx.md#interface-LaTeXMarkdown) | constant | ×42 | ×69 | Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. | `src/frontend/components/content/LaTeXMarkdown.tsx:11-16` |
| [`FileLinks`](content/markdown/loadRenderer.ts.md#interface-FileLinks) | re-export | ×9 | ×16 | from src/frontend/components/content/markdown/loadRenderer.ts | `src/frontend/components/content/LaTeXMarkdown.tsx:8` |
| [`FileLinks`](content/markdown/loadRenderer.ts.md#interface-FileLinks) | interface | ×9 | ×16 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/markdown/loadRenderer.ts:5-9` |
| [`PlotElement`](content/PlotElement.tsx.md#interface-PlotElement) | constant | ×8 | ×10 | Memoized: a canvas renders its plots anew on every frame of a pan or zoom | `src/frontend/components/content/PlotElement.tsx:106-258` |
| [`Passages`](content/passages/Passages.tsx.md#interface-Passages) | function | ×6 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:62-178` |
| [`AskProps`](content/passages/Passages.tsx.md#interface-AskProps) | interface | ×5 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:30` |
| [`FileImage`](content/MissingFile.tsx.md#interface-FileImage) | function | ×5 | ×5 |  | `src/frontend/components/content/MissingFile.tsx:44-49` |
| [`CommentTray`](content/passages/CommentTray.tsx.md#interface-CommentTray) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/CommentTray.tsx:15-53` |
| [`HtmlFrame`](content/HtmlFrame.tsx.md#interface-HtmlFrame) | function | ×4 | ×4 |  | `src/frontend/components/content/HtmlFrame.tsx:53-87` |
| [`LazyPdfViewer`](content/LazyPdfViewer.tsx.md#interface-LazyPdfViewer) | constant | ×4 | ×4 | Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle | `src/frontend/components/content/LazyPdfViewer.tsx:10` |
| [`PdfDocument`](content/pdf/pdfLayout.ts.md#interface-PdfDocument) | type | ×4 | ×7 |  | `src/frontend/components/content/pdf/pdfLayout.ts:4` |
| [`VisualOutputs`](content/VisualActions.tsx.md#interface-VisualOutputs) | function | ×4 | ×8 | Marks `children` as the output of a chat or thread, whose visuals can be saved. | `src/frontend/components/content/VisualActions.tsx:32-34` |
| [`MissingFile`](content/MissingFile.tsx.md#interface-MissingFile) | function | ×3 | ×3 | Says that the file `name` is missing; `fontSize` (px) scales the whole notice. | `src/frontend/components/content/MissingFile.tsx:10-22` |
| [`RENDER_WIDTH`](content/pdf/pdfLayout.ts.md#interface-RENDER_WIDTH) | constant | ×3 | ×3 | Widest a page draws at zoom 1, in px. | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`WholeOutput`](content/WholeOutput.tsx.md#interface-WholeOutput) | function | ×3 | ×6 |  | `src/frontend/components/content/WholeOutput.tsx:10-18` |
| [`commentsFor`](content/passages/commentStore.ts.md#interface-commentsFor) | function | ×3 | ×4 |  | `src/frontend/components/content/passages/commentStore.ts:29-36` |
| [`loadMarkdownRenderer`](content/markdown/loadRenderer.ts.md#interface-loadMarkdownRenderer) | function | ×3 | ×3 | Load the renderer unless it is there; a load that failed is tried again by the next call. | `src/frontend/components/content/markdown/loadRenderer.ts:50-53` |
| [`useLoadFailure`](content/MissingFile.tsx.md#interface-useLoadFailure) | function | ×3 | ×3 |  | `src/frontend/components/content/MissingFile.tsx:29-35` |
| [`useSendComments`](content/passages/useSendComments.ts.md#interface-useSendComments) | function | ×3 | ×3 | `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. | `src/frontend/components/content/passages/useSendComments.ts:10-31` |
| [`visualTitle`](content/visualFiles.ts.md#interface-visualTitle) | constant | ×3 | ×3 | The file name without the ending of a visual. | `src/frontend/components/content/visualFiles.ts:10` |
| [`AppPreviewFrame`](content/AppPreviewFrame.tsx.md#interface-AppPreviewFrame) | function | ×2 | ×2 |  | `src/frontend/components/content/AppPreviewFrame.tsx:6-18` |
| [`AskCard`](content/passages/PassageCards.tsx.md#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:59-97` |
| [`AssistantChat`](content/AssistantChat.tsx.md#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer. `renderActions` adds controls under finished replies, not under failed ones;… | `src/frontend/components/content/AssistantChat.tsx:139-196` |
| [`FileVideo`](content/MissingFile.tsx.md#interface-FileVideo) | function | ×2 | ×2 |  | `src/frontend/components/content/MissingFile.tsx:51-55` |
| [`MarkdownBlock`](content/MarkdownBlock.tsx.md#interface-MarkdownBlock) | function | ×2 | ×2 | `onOpenLine` gets the 0-based number of a clicked line that `isLineOpenable` accepts. | `src/frontend/components/content/MarkdownBlock.tsx:18-39` |
| [`PAGE_SIDE_GAP`](content/pdf/pdfLayout.ts.md#interface-PAGE_SIDE_GAP) | constant | ×2 | ×2 | Px left and right of a fitted page. | `src/frontend/components/content/pdf/pdfLayout.ts:12` |
| [`PDF_SCOPES`](content/pdf/pdfPassages.ts.md#interface-PDF_SCOPES) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfPassages.ts:21-30` |
| [`PdfPageBox`](content/PdfViewer.tsx.md#interface-PdfPageBox) | type | ×2 | ×2 | Page `width`, and the space above the first page and below the last, in px. | `src/frontend/components/content/PdfViewer.tsx:24` |
| [`PdfReveal`](content/PdfViewer.tsx.md#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: the page's first text line that holds one of `words`, else `y` PDF points down from its top.… | `src/frontend/components/content/PdfViewer.tsx:27` |
| [`PdfWord`](content/pdf/pdfText.ts.md#interface-PdfWord) | type | ×2 | ×2 | The word at a double-clicked spot: `text` (empty when none), the clicked character's `offset` in it in code points, and… | `src/frontend/components/content/pdf/pdfText.ts:12` |
| [`PlotDraft`](content/PlotDraft.tsx.md#interface-PlotDraft) | function | ×2 | ×2 |  | `src/frontend/components/content/PlotDraft.tsx:6-12` |
| [`ReadPassage`](content/passages/Passages.tsx.md#interface-ReadPassage) | interface | ×2 | ×2 | What a surface knows about a selected range. | `src/frontend/components/content/passages/Passages.tsx:20-26` |
| [`SelectedPassage`](content/passages/Passages.tsx.md#interface-SelectedPassage) | interface | ×2 | ×3 |  | `src/frontend/components/content/passages/Passages.tsx:28` |
| [`commentsMessage`](content/passages/passage.ts.md#interface-commentsMessage) | function | ×2 | ×2 | `comments` as one message to an agent: each document named once, then its comments in reading order. | `src/frontend/components/content/passages/passage.ts:151-159` |
| [`elementOf`](content/passages/shownText.ts.md#interface-elementOf) | constant | ×2 | ×2 | `node` itself, or the element around a text. | `src/frontend/components/content/passages/shownText.ts:7` |
| [`frameFontSize`](content/MissingFile.tsx.md#interface-frameFontSize) | function | ×2 | ×2 | The notice's `fontSize` in a frame `width` canvas units wide, readable at any zoom that shows the frame whole. | `src/frontend/components/content/MissingFile.tsx:25-27` |
| [`isDiagramPath`](content/visualFiles.ts.md#interface-isDiagramPath) | constant | ×2 | ×2 |  | `src/frontend/components/content/visualFiles.ts:7` |
| [`isPlotPath`](content/visualFiles.ts.md#interface-isPlotPath) | constant | ×2 | ×4 |  | `src/frontend/components/content/visualFiles.ts:6` |
| [`passageText`](content/passages/passageText.ts.md#interface-passageText) | function | ×2 | ×2 | The Markdown of `range`, the current selection, null when it reaches out of `container`. | `src/frontend/components/content/passages/passageText.ts:20-30` |
| [`readPdfPassage`](content/pdf/pdfPassages.ts.md#interface-readPdfPassage) | function | ×2 | ×2 | The selected text when it lies on one page. | `src/frontend/components/content/pdf/pdfPassages.ts:33-38` |
| [`useAssistantChat`](content/AssistantChat.tsx.md#interface-useAssistantChat) | function | ×2 | ×2 | A chat whose whole history and `systemPrompt` go with every turn; nothing is stored. | `src/frontend/components/content/AssistantChat.tsx:70-96` |
| [`useComments`](content/passages/commentStore.ts.md#interface-useComments) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:124-126` |
| [`useOneShotStream`](content/AssistantChat.tsx.md#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question; when it fails, `text` keeps what arrived. | `src/frontend/components/content/AssistantChat.tsx:99-116` |
| [`withBlockBelow`](content/markdown/insertBlock.ts.md#interface-withBlockBelow) | function | ×2 | ×2 | `source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which… | `src/frontend/components/content/markdown/insertBlock.ts:6-11` |
| [`DIAGRAM_EXTENSION`](content/visualFiles.ts.md#interface-DIAGRAM_EXTENSION) | constant | ×1 | ×1 |  | `src/frontend/components/content/visualFiles.ts:4` |
| [`LazyPdfPages`](content/LazyPdfViewer.tsx.md#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:28-31` |
| [`Outline`](content/markdown/Outline.tsx.md#interface-Outline) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/Outline.tsx:28-55` |
| [`PAGE_GAP`](content/pdf/pdfLayout.ts.md#interface-PAGE_GAP) | constant | ×1 | ×1 | Px between two pages. | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PDF_OPTIONS`](content/pdf/pdfjsWorker.ts.md#interface-PDF_OPTIONS) | constant | ×1 | ×1 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:9` |
| [`PassageActions`](content/passages/PassageActions.tsx.md#interface-PassageActions) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/PassageActions.tsx:20-34` |
| [`PdfViewer`](content/PdfViewer.tsx.md#interface-PdfViewer) | function | ×1 | ×2 | Shows a PDF's pages in a scroller with zoom controls. A new `url` starts over, unless `documentKey` stays the same. | `src/frontend/components/content/PdfViewer.tsx:47-419` |
| [`SendStopButton`](content/AssistantChat.tsx.md#interface-SendStopButton) | function | ×1 | ×1 |  | `src/frontend/components/content/AssistantChat.tsx:118-136` |
| [`Visual`](content/VisualActions.tsx.md#interface-Visual) | interface | ×1 | ×1 |  | `src/frontend/components/content/VisualActions.tsx:20-27` |
| [`VisualActions`](content/VisualActions.tsx.md#interface-VisualActions) | function | ×1 | ×1 |  | `src/frontend/components/content/VisualActions.tsx:44-59` |
| [`anchorOfLines`](content/passages/passage.ts.md#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank. | `src/frontend/components/content/passages/passage.ts:94-101` |
| [`blocksShownBy`](content/markdown/sourceBlocks.ts.md#interface-blocksShownBy) | function | ×1 | ×1 | The blocks of `source`, or null when they are not one to one what `elements` show. | `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` |
| [`clearComments`](content/passages/commentStore.ts.md#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:78-80` |
| [`followAnchorLink`](content/markdown/anchors.ts.md#interface-followAnchorLink) | function | ×1 | ×1 | Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there. | `src/frontend/components/content/markdown/anchors.ts:53-61` |
| [`formulaSource`](content/markdown/katex.ts.md#interface-formulaSource) | function | ×1 | ×1 | The formula as it is written in markdown, shown until KaTeX is loaded. | `src/frontend/components/content/markdown/katex.ts:37-40` |
| [`holdsWordsOf`](content/passages/passage.ts.md#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by. | `src/frontend/components/content/passages/passage.ts:108-113` |
| [`katexIfLoaded`](content/markdown/katex.ts.md#interface-katexIfLoaded) | constant | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:10` |
| [`linesOf`](content/passages/passage.ts.md#interface-linesOf) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:115-119` |
| [`loadKatex`](content/markdown/katex.ts.md#interface-loadKatex) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:12-22` |
| [`locate`](content/passages/passage.ts.md#interface-locate) | function | ×1 | ×1 | Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best. | `src/frontend/components/content/passages/passage.ts:75-91` |
| [`moveComments`](content/passages/commentStore.ts.md#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:82-87` |
| [`pdfSpotsOf`](content/pdf/pdfPassages.ts.md#interface-pdfSpotsOf) | function | ×1 | ×1 | The first and the last word of `range`, none when it lies outside the pages. | `src/frontend/components/content/pdf/pdfPassages.ts:52-60` |
| [`preloadPdfViewer`](content/LazyPdfViewer.tsx.md#interface-preloadPdfViewer) | function | ×1 | ×1 | Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer. | `src/frontend/components/content/LazyPdfViewer.tsx:22-26` |
| [`readPageAspects`](content/pdf/pdfLayout.ts.md#interface-readPageAspects) | function | ×1 | ×1 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:35-37` |
| [`relocateComments`](content/passages/commentStore.ts.md#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:105-117` |
| [`selectionToMarkdown`](content/markdown/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×1 | ×1 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:136-145` |
| [`singleDollarEnd`](content/markdown/math.ts.md#interface-singleDollarEnd) | function | ×1 | ×1 | Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. | `src/frontend/components/content/markdown/math.ts:50-59` |
| [`sourcePlaceOf`](content/passages/sourceLines.ts.md#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. A passage not found… | `src/frontend/components/content/passages/sourceLines.ts:32-50` |
| [`takeComments`](content/passages/commentStore.ts.md#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:65-69` |
| [`updateComment`](content/passages/commentStore.ts.md#interface-updateComment) | function | ×1 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:50-52` |
| [`useIsVisualOutput`](content/VisualActions.tsx.md#interface-useIsVisualOutput) | constant | ×1 | ×1 |  | `src/frontend/components/content/VisualActions.tsx:36` |
| [`wholeWords`](content/passages/shownText.ts.md#interface-wholeWords) | function | ×1 | ×1 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:65-72` |

**`LaTeXMarkdown`** · `src/frontend/components/content/LaTeXMarkdown.tsx:11-16` · constant · ×42 files · ×69 uses

```tsx
export const LaTeXMarkdown
```

Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`.

**`FileLinks`** · `src/frontend/components/content/LaTeXMarkdown.tsx:8` · re-export · ×9 files · ×16 uses

Defined in [`src/frontend/components/content/markdown/loadRenderer.ts`](content/markdown/loadRenderer.ts.md#interface-FileLinks)

**`FileLinks`** · `src/frontend/components/content/markdown/loadRenderer.ts:5-9` · interface · ×9 files · ×16 uses

```ts
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:106-258` · constant · ×8 files · ×10 uses

```tsx
export const PlotElement
```

Memoized: a canvas renders its plots anew on every frame of a pan or zoom

**`Passages`** · `src/frontend/components/content/passages/Passages.tsx:62-178` · function · ×6 files · ×6 uses

```tsx
export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps)
```

**`AskProps`** · `src/frontend/components/content/passages/Passages.tsx:30` · interface · ×5 files · ×6 uses

```tsx
export interface AskProps
```

**`FileImage`** · `src/frontend/components/content/MissingFile.tsx:44-49` · function · ×5 files · ×5 uses

```tsx
export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">)
```

**`CommentTray`** · `src/frontend/components/content/passages/CommentTray.tsx:15-53` · function · ×4 files · ×4 uses

```tsx
export function CommentTray({ recipient, onSend, isSending = false, className }: {
  recipient: string
  /** Absent above a composer, whose next message takes them along. */
  onSend?: () => void
  isSending?: boolean
  className?: string
})
```

**`HtmlFrame`** · `src/frontend/components/content/HtmlFrame.tsx:53-87` · function · ×4 files · ×4 uses

```tsx
export function HtmlFrame({ html, title, bridge, onScriptError }: HtmlFrameProps)
```

**`LazyPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:10` · constant · ×4 files · ×4 uses

```tsx
export const LazyPdfViewer
```

Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:4` · type · ×4 files · ×7 uses

```ts
export type PdfDocument
```

**`VisualOutputs`** · `src/frontend/components/content/VisualActions.tsx:32-34` · function · ×4 files · ×8 uses

```tsx
export function VisualOutputs({ children }: { children: ReactNode })
```

Marks `children` as the output of a chat or thread, whose visuals can be saved.

**`MissingFile`** · `src/frontend/components/content/MissingFile.tsx:10-22` · function · ×3 files · ×3 uses

```tsx
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string })
```

Says that the file `name` is missing; `fontSize` (px) scales the whole notice.

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×3 files · ×3 uses

```ts
export const RENDER_WIDTH
```

Widest a page draws at zoom 1, in px.

**`WholeOutput`** · `src/frontend/components/content/WholeOutput.tsx:10-18` · function · ×3 files · ×6 uses

```tsx
export function WholeOutput({ text, shortened, children }: {
  text: string
  shortened: ShortenedOutput | undefined
  children: (text: string) => ReactNode
})
```

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:29-36` · function · ×3 files · ×4 uses

```ts
export function commentsFor(recipient: string): readonly PassageComment[]
```

**`loadMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:50-53` · function · ×3 files · ×3 uses

```ts
export function loadMarkdownRenderer(): void
```

Load the renderer unless it is there; a load that failed is tried again by the next call.

**`useLoadFailure`** · `src/frontend/components/content/MissingFile.tsx:29-35` · function · ×3 files · ×3 uses

```tsx
export function useLoadFailure(source: string | undefined)
```

**`useSendComments`** · `src/frontend/components/content/passages/useSendComments.ts:10-31` · function · ×3 files · ×3 uses

```ts
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
})
```

`prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message.

**`visualTitle`** · `src/frontend/components/content/visualFiles.ts:10` · constant · ×3 files · ×3 uses

```ts
export const visualTitle
```

The file name without the ending of a visual.

**`AppPreviewFrame`** · `src/frontend/components/content/AppPreviewFrame.tsx:6-18` · function · ×2 files · ×2 uses

```tsx
export function AppPreviewFrame({ title, src, ref }: { title: string; src: string; ref?: Ref<HTMLIFrameElement> })
```

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:59-97` · function · ×2 files · ×2 uses

```tsx
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer })
```

Asks and shows the answer in place; another question may follow, the card stays until it is closed.

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:139-196` · function · ×2 files · ×2 uses

```tsx
export function AssistantChat({ chat, inputLabel, placeholder, disabled = false, surfaceClassName = "bg-surface", renderActions }: {
  chat: AssistantChatState
  inputLabel: string
  placeholder?: string
  disabled?: boolean
  surfaceClassName?: string
  renderActions?: (content: string) => ReactNode
})
```

Message list and composer. `renderActions` adds controls under finished replies, not under failed ones; `surfaceClassName` is the background of the user's messages.

**`FileVideo`** · `src/frontend/components/content/MissingFile.tsx:51-55` · function · ×2 files · ×2 uses

```tsx
export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">)
```

**`MarkdownBlock`** · `src/frontend/components/content/MarkdownBlock.tsx:18-39` · function · ×2 files · ×2 uses

```tsx
export function MarkdownBlock({ text, onOpenLine, isLineOpenable = () => false }: {
  text: string
  onOpenLine?: (line: number) => void
  isLineOpenable?: (line: number) => boolean
})
```

`onOpenLine` gets the 0-based number of a clicked line that `isLineOpenable` accepts.

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:12` · constant · ×2 files · ×2 uses

```ts
export const PAGE_SIDE_GAP
```

Px left and right of a fitted page.

**`PDF_SCOPES`** · `src/frontend/components/content/pdf/pdfPassages.ts:21-30` · constant · ×2 files · ×2 uses

```ts
export const PDF_SCOPES: PassageScopes
```

**`PdfPageBox`** · `src/frontend/components/content/PdfViewer.tsx:24` · type · ×2 files · ×2 uses

```tsx
export type PdfPageBox
```

Page `width`, and the space above the first page and below the last, in px.

**`PdfReveal`** · `src/frontend/components/content/PdfViewer.tsx:27` · type · ×2 files · ×2 uses

```tsx
export type PdfReveal
```

A spot to bring into view: the page's first text line that holds one of `words`, else `y` PDF points down from its top. A new `key` reveals it again.

**`PdfWord`** · `src/frontend/components/content/pdf/pdfText.ts:12` · type · ×2 files · ×2 uses

```ts
export type PdfWord
```

The word at a double-clicked spot: `text` (empty when none), the clicked character's `offset` in it in code points, and its `occurrence` among the equal words of its rendered line, both 0-based.

**`PlotDraft`** · `src/frontend/components/content/PlotDraft.tsx:6-12` · function · ×2 files · ×2 uses

```tsx
export function PlotDraft({ url, name }: { url: string; name: string })
```

**`ReadPassage`** · `src/frontend/components/content/passages/Passages.tsx:20-26` · interface · ×2 files · ×2 uses

```tsx
export interface ReadPassage
```

What a surface knows about a selected range.

**`SelectedPassage`** · `src/frontend/components/content/passages/Passages.tsx:28` · interface · ×2 files · ×3 uses

```tsx
export interface SelectedPassage extends ReadPassage
```

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:151-159` · function · ×2 files · ×2 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent: each document named once, then its comments in reading order.

**`elementOf`** · `src/frontend/components/content/passages/shownText.ts:7` · constant · ×2 files · ×2 uses

```ts
export const elementOf
```

`node` itself, or the element around a text.

**`frameFontSize`** · `src/frontend/components/content/MissingFile.tsx:25-27` · function · ×2 files · ×2 uses

```tsx
export function frameFontSize(width: number): number
```

The notice's `fontSize` in a frame `width` canvas units wide, readable at any zoom that shows the frame whole.

**`isDiagramPath`** · `src/frontend/components/content/visualFiles.ts:7` · constant · ×2 files · ×2 uses

```ts
export const isDiagramPath
```

**`isPlotPath`** · `src/frontend/components/content/visualFiles.ts:6` · constant · ×2 files · ×4 uses

```ts
export const isPlotPath
```

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:20-30` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The Markdown of `range`, the current selection, null when it reaches out of `container`.

**`readPdfPassage`** · `src/frontend/components/content/pdf/pdfPassages.ts:33-38` · function · ×2 files · ×2 uses

```ts
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null
```

The selected text when it lies on one page.

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:70-96` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

A chat whose whole history and `systemPrompt` go with every turn; nothing is stored.

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:124-126` · function · ×2 files · ×2 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:99-116` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string)
```

One streamed reply to a single question; when it fails, `text` keeps what arrived.

**`withBlockBelow`** · `src/frontend/components/content/markdown/insertBlock.ts:6-11` · function · ×2 files · ×2 uses

```ts
export function withBlockBelow(source: string, cursor: number | null, block: string): string
```

`source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which must stay first.

**`DIAGRAM_EXTENSION`** · `src/frontend/components/content/visualFiles.ts:4` · constant · ×1 files · ×1 uses

```ts
export const DIAGRAM_EXTENSION
```

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:28-31` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:28-55` · function · ×1 files · ×1 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×1 files · ×1 uses

```ts
export const PAGE_GAP
```

Px between two pages.

**`PDF_OPTIONS`** · `src/frontend/components/content/pdf/pdfjsWorker.ts:9` · constant · ×1 files · ×1 uses

```ts
export const PDF_OPTIONS
```

`options` of every react-pdf `Document`: one object, since a changed identity reloads the document.

**`PassageActions`** · `src/frontend/components/content/passages/PassageActions.tsx:20-34` · function · ×1 files · ×1 uses

```tsx
export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void })
```

**`PdfViewer`** · `src/frontend/components/content/PdfViewer.tsx:47-419` · function · ×1 files · ×2 uses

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
  onPageRenderSettled,
  onLoadFailed,
  pageBox,
  onPageDoubleClick,
  reveal,
}: {
  /** Must name bytes that never change: the file loads in ranges, and those of two builds mix into an invalid PDF. */
  url: string
  /** Gets the first page's height / width. */
  onPageAspect?: (ratio: number) => void
  initialPage?: number
  onPageChange?: (page: number) => void
  /** Px of the viewer under a floating bar: pages start below it and scroll on underneath. */
  topInset?: number
  /** Draws over each page, unclipped. `pageWidth` is the rendered width in px. */
  renderPageOverlay?: (page: number, pageWidth: number, pageCount: number) => ReactNode
  onScrollerChange?: (scroller: HTMLDivElement | null) => void
  /** A new `url` under the same key replaces the shown pages once its own have drawn, and keeps zoom and scroll position. */
  documentKey?: string
  /** Gets the shown url each time one of its pages finished drawing, or failed to, and when a new url swaps in. */
  onPageRenderSettled?: (url: string) => void
  /** Gets a url whose document did not load. */
  onLoadFailed?: (url: string) => void
  pageBox?: PdfPageBox
  /** Gets the spot in PDF points from the page's top-left corner, and the word selected there or else nearest to it. */
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  /** Scrolls to its spot once the document has laid out, and marks it briefly. */
  reveal?: PdfReveal
})
```

Shows a PDF's pages in a scroller with zoom controls. A new `url` starts over, unless `documentKey` stays the same.

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:118-136` · function · ×1 files · ×1 uses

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

**`Visual`** · `src/frontend/components/content/VisualActions.tsx:20-27` · interface · ×1 files · ×1 uses

```tsx
export interface Visual
```

**`VisualActions`** · `src/frontend/components/content/VisualActions.tsx:44-59` · function · ×1 files · ×1 uses

```tsx
export function VisualActions({ visual }: { visual: Visual })
```

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:94-101` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank.

**`blocksShownBy`** · `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` · function · ×1 files · ×1 uses

```ts
export function blocksShownBy(elements: readonly Element[], source: string): readonly SourceBlock[] | null
```

The blocks of `source`, or null when they are not one to one what `elements` show.

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:78-80` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:53-61` · function · ×1 files · ×1 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there.

**`formulaSource`** · `src/frontend/components/content/markdown/katex.ts:37-40` · function · ×1 files · ×1 uses

```ts
export function formulaSource(tex: string, isDisplay: boolean): string
```

The formula as it is written in markdown, shown until KaTeX is loaded.

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:108-113` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by.

**`katexIfLoaded`** · `src/frontend/components/content/markdown/katex.ts:10` · constant · ×1 files · ×1 uses

```ts
export const katexIfLoaded
```

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:115-119` · function · ×1 files · ×1 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

**`loadKatex`** · `src/frontend/components/content/markdown/katex.ts:12-22` · function · ×1 files · ×1 uses

```ts
export function loadKatex(): Promise<Katex>
```

**`locate`** · `src/frontend/components/content/passages/passage.ts:75-91` · function · ×1 files · ×1 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best.

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:82-87` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

**`pdfSpotsOf`** · `src/frontend/components/content/pdf/pdfPassages.ts:52-60` · function · ×1 files · ×1 uses

```ts
export function pdfSpotsOf(range: Range): PdfSpot[]
```

The first and the last word of `range`, none when it lies outside the pages.

**`preloadPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:22-26` · function · ×1 files · ×1 uses

```tsx
export function preloadPdfViewer(): void
```

Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer.

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:105-117` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

**`selectionToMarkdown`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:136-145` · function · ×1 files · ×1 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

**`singleDollarEnd`** · `src/frontend/components/content/markdown/math.ts:50-59` · function · ×1 files · ×1 uses

```ts
export function singleDollarEnd(text: string, open: number): number
```

Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar.

Pandoc's rule: no space after the opening and before the closing `$`. Stricter than pandoc, no letter, digit or `_`
follows the closing one, so `"$HOME" "$PATH"` stays text.

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:32-50` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.
A passage not found inside its blocks (a formula, an entity) gets the place of the whole blocks.

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:65-69` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:50-52` · function · ×1 files · ×2 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

**`useIsVisualOutput`** · `src/frontend/components/content/VisualActions.tsx:36` · constant · ×1 files · ×1 uses

```tsx
export const useIsVisualOutput
```

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:65-72` · function · ×1 files · ×1 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.
