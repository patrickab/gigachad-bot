# `src/frontend/components/content`

Shared viewers for content anywhere in the app: markdown, PDFs, untrusted HTML, charts and a small assistant chat.

Chats, documents, canvases, the phone UI and plugins show the same kinds of content, much of it written by models. These components give each kind one look and behaviour, and keep the hard parts in one place: isolating foreign HTML from the user's session, loading heavy PDF, chart and markdown libraries only when needed, and replacing a missing file with a clear notice.

Most components work on their own; markdown and PDF are assembled from parts. The markdown component (`LaTeXMarkdown.tsx`) draws with the renderer in `markdown/`, which it loads on first use, and when its host accepts changes hands back the whole source with each edit applied. The PDF viewer (`PdfViewer.tsx`), which most surfaces load on demand through `LazyPdfViewer.tsx`, uses `pdf/` to draw just the pages near the visible area. When its host names the document with a stable key, it loads a rebuilt version, which comes under a new address, hidden until the pages near the visible area have drawn or failed to; a rebuilt document that cannot be loaded replaces the shown one with its error. Without that key a new address starts over. A view can also plug in passage comments (`passages/`): the user selects text and comments on it or asks about it, and comments wait until they are sent to an agent as one message. Plots and diagrams that a chat or thread produced offer Copy and Save as a document (`VisualActions.tsx`), and a copy that fails is shown as failed. A running preview of an app is framed by `AppPreviewFrame.tsx`, whose sandbox does allow same-origin access.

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

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`markdown/`](content/markdown.md)                  | Styles, rendering rules, copying and in-place editing for markdown shown in the app. |
| [`passages/`](content/passages.md)                  | ? |
| [`pdf/`](content/pdf.md)                            | Building blocks of the app's PDF viewer: drawing pages, zooming, theme tinting, finding words, and a small preview. |
| [`AssistantChat.tsx`](content/AssistantChat.tsx.md) | Reusable small assistant chat: streams model replies and shows the message list with a composer. |
| [`HtmlFrame.tsx`](content/HtmlFrame.tsx.md)         | Shows an untrusted HTML document in an isolated frame that cannot reach the app or the network APIs. |
| [`LaTeXMarkdown.tsx`](content/LaTeXMarkdown.tsx.md) | The app's markdown component: every surface renders markdown through it, loading the real renderer on first use. |
| [`LazyPdfViewer.tsx`](content/LazyPdfViewer.tsx.md) | Loads the PDF viewer and the PDF page preview on demand, in the browser only. |
| [`MissingFile.tsx`](content/MissingFile.tsx.md)     | The shared "File missing" placeholder, with image and video elements that fall back to it. |
| [`PdfViewer.tsx`](content/PdfViewer.tsx.md)         | The scrolling PDF viewer: zoom, page tracking, jump to a spot, and flash-free replacement by a rebuilt PDF. |
| [`PlotDraft.tsx`](content/PlotDraft.tsx.md)         | The draft of a plot as the image its model got (tool `show_plot`), in the call that drew it; the whole image opens in a… |
| [`PlotElement.tsx`](content/PlotElement.tsx.md)     | Shows a Plotly chart from an agent, notebook or saved figure, with zoom, fullscreen, copy, save and download. |
| [`VisualActions.tsx`](content/VisualActions.tsx.md) | The Copy and Save buttons of a plot or diagram that a chat or agent thread produced. |
| [`WholeOutput.tsx`](content/WholeOutput.tsx.md)     | The whole text of a tool output, for the opened part of a tool row (desktop and phone). |
| [`plotTheme.ts`](content/plotTheme.ts.md)           | Decides the colors, height and layout defaults of the app's Plotly charts so they match the app's theme. |
| [`visualFiles.ts`](content/visualFiles.ts.md)       | How a saved visual is told from other documents: by the ending of its file name (`VisualActions.tsx` stores them). |

## Imports from

- [`src/frontend/components/diagram/`](diagram.md)
- [`src/frontend/components/ui/`](ui.md)
- [`src/frontend/components/ui/composerEditor/`](ui/composerEditor.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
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
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/findings/`](../features/pi/findings.md)
- [`src/frontend/features/plugins/`](../features/plugins.md)
- [`src/frontend/features/schedules/`](../features/schedules.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../features/zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LaTeXMarkdown`](content/LaTeXMarkdown.tsx.md#interface-LaTeXMarkdown) | constant | ×44 | ×74 | Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. | `src/frontend/components/content/LaTeXMarkdown.tsx:13-18` |
| [`FileLinks`](content/markdown/loadRenderer.ts.md#interface-FileLinks) | re-export | ×9 | ×17 | from src/frontend/components/content/markdown/loadRenderer.ts | `src/frontend/components/content/LaTeXMarkdown.tsx:10` |
| [`FileLinks`](content/markdown/loadRenderer.ts.md#interface-FileLinks) | interface | ×9 | ×17 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/markdown/loadRenderer.ts:7-11` |
| [`PlotElement`](content/PlotElement.tsx.md#interface-PlotElement) | constant | ×9 | ×11 | Renders a figure a plot tool produced. Theme values remain defaults the model can override; dimensions and hover… | `src/frontend/components/content/PlotElement.tsx:104-261` |
| [`AskProps`](content/passages/Passages.tsx.md#interface-AskProps) | interface | ×6 | ×7 | What an ask surface draws at the passage, `AskCard` with its own way to an answer. | `src/frontend/components/content/passages/Passages.tsx:34` |
| [`Passages`](content/passages/Passages.tsx.md#interface-Passages) | function | ×6 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:68-183` |
| [`FileImage`](content/MissingFile.tsx.md#interface-FileImage) | function | ×5 | ×5 | An `&lt;img>` that shows `MissingFile` once its source fails to load. | `src/frontend/components/content/MissingFile.tsx:52-57` |
| [`CommentTray`](content/passages/CommentTray.tsx.md#interface-CommentTray) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/CommentTray.tsx:15-53` |
| [`HtmlFrame`](content/HtmlFrame.tsx.md#interface-HtmlFrame) | function | ×4 | ×4 |  | `src/frontend/components/content/HtmlFrame.tsx:95-136` |
| [`LazyPdfViewer`](content/LazyPdfViewer.tsx.md#interface-LazyPdfViewer) | constant | ×4 | ×4 | The single lazy entry point into PdfViewer and PdfPages. It lives in its own module on purpose: a dynamic import is… | `src/frontend/components/content/LazyPdfViewer.tsx:10-13` |
| [`PdfDocument`](content/pdf/pdfLayout.ts.md#interface-PdfDocument) | type | ×4 | ×7 |  | `src/frontend/components/content/pdf/pdfLayout.ts:3` |
| [`VisualOutputs`](content/VisualActions.tsx.md#interface-VisualOutputs) | function | ×4 | ×8 | Marks `children` as the output of a chat or thread, whose visuals can be saved. | `src/frontend/components/content/VisualActions.tsx:31-33` |
| [`commentsFor`](content/passages/commentStore.ts.md#interface-commentsFor) | function | ×4 | ×6 |  | `src/frontend/components/content/passages/commentStore.ts:32-39` |
| [`MissingFile`](content/MissingFile.tsx.md#interface-MissingFile) | function | ×3 | ×3 | Says that the file `name` is missing, in place of its content. | `src/frontend/components/content/MissingFile.tsx:16-27` |
| [`WholeOutput`](content/WholeOutput.tsx.md#interface-WholeOutput) | function | ×3 | ×6 |  | `src/frontend/components/content/WholeOutput.tsx:12-20` |
| [`commentsMessage`](content/passages/passage.ts.md#interface-commentsMessage) | function | ×3 | ×3 | `comments` as one message to an agent. | `src/frontend/components/content/passages/passage.ts:162-169` |
| [`loadMarkdownRenderer`](content/markdown/loadRenderer.ts.md#interface-loadMarkdownRenderer) | function | ×3 | ×3 | Load the renderer unless it is there; a load that failed is tried again by the next call. | `src/frontend/components/content/markdown/loadRenderer.ts:52-55` |
| [`useLoadFailure`](content/MissingFile.tsx.md#interface-useLoadFailure) | function | ×3 | ×3 | Whether loading `source` failed, as reported through `onError`. | `src/frontend/components/content/MissingFile.tsx:35-41` |
| [`useSendComments`](content/passages/useSendComments.ts.md#interface-useSendComments) | function | ×3 | ×3 | `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. | `src/frontend/components/content/passages/useSendComments.ts:10-31` |
| [`visualTitle`](content/visualFiles.ts.md#interface-visualTitle) | constant | ×3 | ×3 | `name` as the user gave it. | `src/frontend/components/content/visualFiles.ts:11` |
| [`AskCard`](content/passages/PassageCards.tsx.md#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:60-98` |
| [`AssistantChat`](content/AssistantChat.tsx.md#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed… | `src/frontend/components/content/AssistantChat.tsx:147-205` |
| [`FileVideo`](content/MissingFile.tsx.md#interface-FileVideo) | function | ×2 | ×2 | A `&lt;video>` that shows `MissingFile` once its source fails to load. | `src/frontend/components/content/MissingFile.tsx:60-64` |
| [`PDF_SCOPES`](content/pdf/pdfPassages.ts.md#interface-PDF_SCOPES) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfPassages.ts:22-31` |
| [`PdfPageBox`](content/PdfViewer.tsx.md#interface-PdfPageBox) | type | ×2 | ×2 | Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last. | `src/frontend/components/content/PdfViewer.tsx:37` |
| [`PdfReveal`](content/PdfViewer.tsx.md#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of… | `src/frontend/components/content/PdfViewer.tsx:40` |
| [`PdfWord`](content/pdf/pdfText.ts.md#interface-PdfWord) | type | ×2 | ×2 | The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it… | `src/frontend/components/content/pdf/pdfText.ts:13` |
| [`PlotDraft`](content/PlotDraft.tsx.md#interface-PlotDraft) | function | ×2 | ×2 |  | `src/frontend/components/content/PlotDraft.tsx:7-13` |
| [`RENDER_WIDTH`](content/pdf/pdfLayout.ts.md#interface-RENDER_WIDTH) | constant | ×2 | ×2 | Max render width in px, and vertical gap between pages in px. | `src/frontend/components/content/pdf/pdfLayout.ts:7` |
| [`ReadPassage`](content/passages/Passages.tsx.md#interface-ReadPassage) | interface | ×2 | ×2 | What a surface knows about a selected range. | `src/frontend/components/content/passages/Passages.tsx:23-29` |
| [`SelectedPassage`](content/passages/Passages.tsx.md#interface-SelectedPassage) | interface | ×2 | ×3 |  | `src/frontend/components/content/passages/Passages.tsx:31` |
| [`frameFontSize`](content/MissingFile.tsx.md#interface-frameFontSize) | function | ×2 | ×2 | `fontSize` for a frame `width` canvas units wide: it scales with the frame, so it reads at any zoom that shows the… | `src/frontend/components/content/MissingFile.tsx:30-32` |
| [`isDiagramPath`](content/visualFiles.ts.md#interface-isDiagramPath) | constant | ×2 | ×2 |  | `src/frontend/components/content/visualFiles.ts:8` |
| [`isPlotPath`](content/visualFiles.ts.md#interface-isPlotPath) | constant | ×2 | ×4 |  | `src/frontend/components/content/visualFiles.ts:7` |
| [`passageText`](content/passages/passageText.ts.md#interface-passageText) | function | ×2 | ×2 | The text of `range`, the current selection, when it lies in `container`; a triple click's range may end at the start of… | `src/frontend/components/content/passages/passageText.ts:21-30` |
| [`readPdfPassage`](content/pdf/pdfPassages.ts.md#interface-readPdfPassage) | function | ×2 | ×2 | The selected text when it lies on one page. | `src/frontend/components/content/pdf/pdfPassages.ts:34-39` |
| [`useAssistantChat`](content/AssistantChat.tsx.md#interface-useAssistantChat) | function | ×2 | ×2 | Stateless-backend chat: the whole history and `systemPrompt` go with every turn. | `src/frontend/components/content/AssistantChat.tsx:75-102` |
| [`useComments`](content/passages/commentStore.ts.md#interface-useComments) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:128-130` |
| [`useOneShotStream`](content/AssistantChat.tsx.md#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`,… | `src/frontend/components/content/AssistantChat.tsx:105-123` |
| [`DIAGRAM_EXTENSION`](content/visualFiles.ts.md#interface-DIAGRAM_EXTENSION) | constant | ×1 | ×1 | Still Markdown to everything that opens it. | `src/frontend/components/content/visualFiles.ts:5` |
| [`LazyPdfPages`](content/LazyPdfViewer.tsx.md#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:15-18` |
| [`LineRange`](content/passages/passage.ts.md#interface-LineRange) | interface | ×1 | ×1 | 1-based and inclusive. | `src/frontend/components/content/passages/passage.ts:27` |
| [`Outline`](content/markdown/Outline.tsx.md#interface-Outline) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/Outline.tsx:30-57` |
| [`PAGE_GAP`](content/pdf/pdfLayout.ts.md#interface-PAGE_GAP) | constant | ×1 | ×1 |  | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`PAGE_SIDE_GAP`](content/pdf/pdfLayout.ts.md#interface-PAGE_SIDE_GAP) | constant | ×1 | ×1 | Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays… | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PDF_OPTIONS`](content/pdf/pdfjsWorker.ts.md#interface-PDF_OPTIONS) | constant | ×1 | ×1 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:8` |
| [`PassageActions`](content/passages/PassageActions.tsx.md#interface-PassageActions) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/PassageActions.tsx:20-34` |
| [`PassageComment`](content/passages/passage.ts.md#interface-PassageComment) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:29-44` |
| [`PdfViewer`](content/PdfViewer.tsx.md#interface-PdfViewer) | function | ×1 | ×2 | PDF viewer with zoom and page tracking. | `src/frontend/components/content/PdfViewer.tsx:76-464` |
| [`SendStopButton`](content/AssistantChat.tsx.md#interface-SendStopButton) | function | ×1 | ×1 | Stop button while streaming, otherwise the send button. | `src/frontend/components/content/AssistantChat.tsx:126-144` |
| [`SourcePlace`](content/passages/sourceLines.ts.md#interface-SourcePlace) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/sourceLines.ts:8` |
| [`Visual`](content/VisualActions.tsx.md#interface-Visual) | interface | ×1 | ×1 |  | `src/frontend/components/content/VisualActions.tsx:20-26` |
| [`VisualActions`](content/VisualActions.tsx.md#interface-VisualActions) | function | ×1 | ×1 |  | `src/frontend/components/content/VisualActions.tsx:44-65` |
| [`anchorOfLines`](content/passages/passage.ts.md#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again. | `src/frontend/components/content/passages/passage.ts:100-107` |
| [`clearComments`](content/passages/commentStore.ts.md#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:81-83` |
| [`elementOf`](content/passages/passageText.ts.md#interface-elementOf) | constant | ×1 | ×1 |  | `src/frontend/components/content/passages/passageText.ts:5` |
| [`followAnchorLink`](content/markdown/anchors.ts.md#interface-followAnchorLink) | function | ×1 | ×1 | Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the… | `src/frontend/components/content/markdown/anchors.ts:55-63` |
| [`formulaSource`](content/markdown/katex.ts.md#interface-formulaSource) | function | ×1 | ×1 | The formula as it is written, so what is copied before KaTeX is there is right too. | `src/frontend/components/content/markdown/katex.ts:40-43` |
| [`holdsWordsOf`](content/passages/passage.ts.md#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False… | `src/frontend/components/content/passages/passage.ts:115-120` |
| [`katexIfLoaded`](content/markdown/katex.ts.md#interface-katexIfLoaded) | constant | ×1 | ×1 | KaTeX if it is loaded already. | `src/frontend/components/content/markdown/katex.ts:13` |
| [`linesOf`](content/passages/passage.ts.md#interface-linesOf) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:122-126` |
| [`loadKatex`](content/markdown/katex.ts.md#interface-loadKatex) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/katex.ts:15-25` |
| [`locate`](content/passages/passage.ts.md#interface-locate) | function | ×1 | ×1 | Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a… | `src/frontend/components/content/passages/passage.ts:81-97` |
| [`moveComments`](content/passages/commentStore.ts.md#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:85-90` |
| [`pdfSpotsOf`](content/pdf/pdfPassages.ts.md#interface-pdfSpotsOf) | function | ×1 | ×1 | The first and the last word of `range`, where SyncTeX looks up the source. | `src/frontend/components/content/pdf/pdfPassages.ts:53-61` |
| [`readPageAspects`](content/pdf/pdfLayout.ts.md#interface-readPageAspects) | function | ×1 | ×1 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:13-22` |
| [`relocateComments`](content/passages/commentStore.ts.md#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:109-121` |
| [`restoreComments`](content/passages/commentStore.ts.md#interface-restoreComments) | function | ×1 | ×3 | Puts `comments` back before those written since; one that is there again already is not doubled. | `src/frontend/components/content/passages/commentStore.ts:75-79` |
| [`rowAndColumn`](content/passages/sourceLines.ts.md#interface-rowAndColumn) | function | ×1 | ×2 | A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column. | `src/frontend/components/content/passages/sourceLines.ts:11-14` |
| [`selectionToMarkdown`](content/markdown/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×1 | ×1 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` |
| [`singleDollarEnd`](content/markdown/math.ts.md#interface-singleDollarEnd) | function | ×1 | ×1 | Index of the closing `$` of the math opened at `open`, or -1 when it is a literal dollar. | `src/frontend/components/content/markdown/math.ts:51-60` |
| [`sourcePlaceOf`](content/passages/sourceLines.ts.md#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. | `src/frontend/components/content/passages/sourceLines.ts:37-55` |
| [`takeComments`](content/passages/commentStore.ts.md#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:68-72` |
| [`updateComment`](content/passages/commentStore.ts.md#interface-updateComment) | function | ×1 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:53-55` |
| [`useIsVisualOutput`](content/VisualActions.tsx.md#interface-useIsVisualOutput) | constant | ×1 | ×1 | Whether visuals here can be saved, see the module comment. | `src/frontend/components/content/VisualActions.tsx:36` |
| [`wholeWords`](content/passages/shownText.ts.md#interface-wholeWords) | function | ×1 | ×1 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:62-69` |

**`LaTeXMarkdown`** · `src/frontend/components/content/LaTeXMarkdown.tsx:13-18` · constant · ×44 files · ×74 uses

```tsx
export const LaTeXMarkdown
```

Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`.

**`FileLinks`** · `src/frontend/components/content/LaTeXMarkdown.tsx:10` · re-export · ×9 files · ×17 uses

Defined in [`src/frontend/components/content/markdown/loadRenderer.ts`](content/markdown/loadRenderer.ts.md#interface-FileLinks)

**`FileLinks`** · `src/frontend/components/content/markdown/loadRenderer.ts:7-11` · interface · ×9 files · ×17 uses

```ts
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:104-261` · constant · ×9 files · ×11 uses

```tsx
export const PlotElement
```

Renders a figure a plot tool produced. Theme values remain defaults the model can
 override; dimensions and hover behavior are controlled by the chat host. Memoized: canvas
 pan/zoom re-renders its host every frame while the figure stays the same object.

**`AskProps`** · `src/frontend/components/content/passages/Passages.tsx:34` · interface · ×6 files · ×7 uses

```tsx
export interface AskProps
```

What an ask surface draws at the passage, `AskCard` with its own way to an answer.

**`Passages`** · `src/frontend/components/content/passages/Passages.tsx:68-183` · function · ×6 files · ×6 uses

```tsx
export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps)
```

**`FileImage`** · `src/frontend/components/content/MissingFile.tsx:52-57` · function · ×5 files · ×5 uses

```tsx
export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">)
```

An `<img>` that shows `MissingFile` once its source fails to load.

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

**`VisualOutputs`** · `src/frontend/components/content/VisualActions.tsx:31-33` · function · ×4 files · ×8 uses

```tsx
export function VisualOutputs({ children }: { children: ReactNode })
```

Marks `children` as the output of a chat or thread, whose visuals can be saved.

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:32-39` · function · ×4 files · ×6 uses

```ts
export function commentsFor(recipient: string): readonly PassageComment[]
```

**`MissingFile`** · `src/frontend/components/content/MissingFile.tsx:16-27` · function · ×3 files · ×3 uses

```tsx
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string })
```

Says that the file `name` is missing, in place of its content.

- Sized in em: `fontSize` (px) scales it as a whole, e.g. in canvas units
- Phrasing content only, markdown shows it inside a paragraph

**`WholeOutput`** · `src/frontend/components/content/WholeOutput.tsx:12-20` · function · ×3 files · ×6 uses

```tsx
export function WholeOutput({ text, shortened, children }: {
  text: string
  shortened: ShortenedOutput | undefined
  children: (text: string) => ReactNode
})
```

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:162-169` · function · ×3 files · ×3 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent.

It never starts with a note: one starting with `/` or `!` would run as a command.

**`loadMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:52-55` · function · ×3 files · ×3 uses

```ts
export function loadMarkdownRenderer(): void
```

Load the renderer unless it is there; a load that failed is tried again by the next call.

**`useLoadFailure`** · `src/frontend/components/content/MissingFile.tsx:35-41` · function · ×3 files · ×3 uses

```tsx
export function useLoadFailure(source: string | undefined)
```

Whether loading `source` failed, as reported through `onError`.

**`useSendComments`** · `src/frontend/components/content/passages/useSendComments.ts:10-31` · function · ×3 files · ×3 uses

```ts
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
})
```

`prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message.

**`visualTitle`** · `src/frontend/components/content/visualFiles.ts:11` · constant · ×3 files · ×3 uses

```ts
export const visualTitle
```

`name` as the user gave it.

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:60-98` · function · ×2 files · ×2 uses

```tsx
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer })
```

Asks and shows the answer in place; another question may follow, the card stays until it is closed.

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:147-205` · function · ×2 files · ×2 uses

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

Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed ones. `surfaceClassName` lifts user messages off their host.

**`FileVideo`** · `src/frontend/components/content/MissingFile.tsx:60-64` · function · ×2 files · ×2 uses

```tsx
export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">)
```

A `<video>` that shows `MissingFile` once its source fails to load.

**`PDF_SCOPES`** · `src/frontend/components/content/pdf/pdfPassages.ts:22-31` · constant · ×2 files · ×2 uses

```ts
export const PDF_SCOPES: PassageScopes
```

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

**`PlotDraft`** · `src/frontend/components/content/PlotDraft.tsx:7-13` · function · ×2 files · ×2 uses

```tsx
export function PlotDraft({ url, name }: { url: string; name: string })
```

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:7` · constant · ×2 files · ×2 uses

```ts
export const RENDER_WIDTH
```

Max render width in px, and vertical gap between pages in px.

**`ReadPassage`** · `src/frontend/components/content/passages/Passages.tsx:23-29` · interface · ×2 files · ×2 uses

```tsx
export interface ReadPassage
```

What a surface knows about a selected range.

**`SelectedPassage`** · `src/frontend/components/content/passages/Passages.tsx:31` · interface · ×2 files · ×3 uses

```tsx
export interface SelectedPassage extends ReadPassage
```

**`frameFontSize`** · `src/frontend/components/content/MissingFile.tsx:30-32` · function · ×2 files · ×2 uses

```tsx
export function frameFontSize(width: number): number
```

`fontSize` for a frame `width` canvas units wide: it scales with the frame, so it reads at any zoom that shows the frame whole.

**`isDiagramPath`** · `src/frontend/components/content/visualFiles.ts:8` · constant · ×2 files · ×2 uses

```ts
export const isDiagramPath
```

**`isPlotPath`** · `src/frontend/components/content/visualFiles.ts:7` · constant · ×2 files · ×4 uses

```ts
export const isPlotPath
```

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:21-30` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The text of `range`, the current selection, when it lies in `container`; a triple click's range may end at the start of whatever follows it.

**`readPdfPassage`** · `src/frontend/components/content/pdf/pdfPassages.ts:34-39` · function · ×2 files · ×2 uses

```ts
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null
```

The selected text when it lies on one page.

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:75-102` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

Stateless-backend chat: the whole history and `systemPrompt` go with every turn.

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:128-130` · function · ×2 files · ×2 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:105-123` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string, { appendErrors }: { appendErrors: boolean })
```

One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`, otherwise `error`.

**`DIAGRAM_EXTENSION`** · `src/frontend/components/content/visualFiles.ts:5` · constant · ×1 files · ×1 uses

```ts
export const DIAGRAM_EXTENSION
```

Still Markdown to everything that opens it.

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:15-18` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```

**`LineRange`** · `src/frontend/components/content/passages/passage.ts:27` · interface · ×1 files · ×1 uses

```ts
export interface LineRange
```

1-based and inclusive.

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

**`PassageActions`** · `src/frontend/components/content/passages/PassageActions.tsx:20-34` · function · ×1 files · ×1 uses

```tsx
export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void })
```

**`PassageComment`** · `src/frontend/components/content/passages/passage.ts:29-44` · interface · ×1 files · ×1 uses

```ts
export interface PassageComment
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

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:126-144` · function · ×1 files · ×1 uses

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

**`SourcePlace`** · `src/frontend/components/content/passages/sourceLines.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface SourcePlace extends LineRange
```

**`Visual`** · `src/frontend/components/content/VisualActions.tsx:20-26` · interface · ×1 files · ×1 uses

```tsx
export interface Visual
```

**`VisualActions`** · `src/frontend/components/content/VisualActions.tsx:44-65` · function · ×1 files · ×1 uses

```tsx
export function VisualActions({ visual }: { visual: Visual })
```

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:100-107` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again.

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

**`elementOf`** · `src/frontend/components/content/passages/passageText.ts:5` · constant · ×1 files · ×1 uses

```ts
export const elementOf
```

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:55-63` · function · ×1 files · ×1 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the root around it.

**`formulaSource`** · `src/frontend/components/content/markdown/katex.ts:40-43` · function · ×1 files · ×1 uses

```ts
export function formulaSource(tex: string, isDisplay: boolean): string
```

The formula as it is written, so what is copied before KaTeX is there is right too.

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:115-120` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False with too few words to tell by.

**`katexIfLoaded`** · `src/frontend/components/content/markdown/katex.ts:13` · constant · ×1 files · ×1 uses

```ts
export const katexIfLoaded
```

KaTeX if it is loaded already.

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:122-126` · function · ×1 files · ×1 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

**`loadKatex`** · `src/frontend/components/content/markdown/katex.ts:15-25` · function · ×1 files · ×1 uses

```ts
export function loadKatex(): Promise<Katex>
```

**`locate`** · `src/frontend/components/content/passages/passage.ts:81-97` · function · ×1 files · ×1 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a caller that looks for many.

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:85-90` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

**`pdfSpotsOf`** · `src/frontend/components/content/pdf/pdfPassages.ts:53-61` · function · ×1 files · ×1 uses

```ts
export function pdfSpotsOf(range: Range): PdfSpot[]
```

The first and the last word of `range`, where SyncTeX looks up the source.

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:13-22` · function · ×1 files · ×1 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:109-121` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

**`restoreComments`** · `src/frontend/components/content/passages/commentStore.ts:75-79` · function · ×1 files · ×3 uses

```ts
export function restoreComments(recipient: string, comments: readonly PassageComment[])
```

Puts `comments` back before those written since; one that is there again already is not doubled.

**`rowAndColumn`** · `src/frontend/components/content/passages/sourceLines.ts:11-14` · function · ×1 files · ×2 uses

```ts
export function rowAndColumn(text: string, offset: number): [number, number]
```

A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column.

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

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:37-55` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:68-72` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:53-55` · function · ×1 files · ×2 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

**`useIsVisualOutput`** · `src/frontend/components/content/VisualActions.tsx:36` · constant · ×1 files · ×1 uses

```tsx
export const useIsVisualOutput
```

Whether visuals here can be saved, see the module comment.

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:62-69` · function · ×1 files · ×1 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.
