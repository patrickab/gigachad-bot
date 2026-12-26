# `src/frontend/features/editor/pdf/PdfAssistant.tsx`

Adds an AI assistant to a PDF: a side chat, questions about selected text, and the extracted text view

Wraps a PDF viewer so a reader can ask a model about the document. Answers rest on the Markdown that MinerU, the PDF text extractor, produces; until it is ready the built-in chat and the questions are disabled.

Consumes:
- The extracted Markdown from the backend, asked for every 5 seconds until it is there or its extraction failed
- Page elements marked `.pdf-page[data-page-number]` in the wrapped viewer, to know the page of a selection
- The model the caller chose
- The top bar's `pdf` slot, which shows on hover or keyboard focus, and stays visible while an ink tool is selected or something in it carries `data-pdf-notice`

Provides:
- A chat in the file panel, which the owner can replace with its own, such as the PDF's agent chat
- A one-shot question card for a selected passage; each question is a fresh call without earlier turns
- A switch between the pages and the extracted text, or in its place a short message that the text could not be extracted
- The backend's advice on a failed extraction: as selectable text over the bottom of the PDF view, also when the owner replaces the chat, and after the failure message in the built-in chat panel and the question card

Invariants:
- Owners key the component by `path`: extraction state and chat are not reset when it changes
- The text is asked for by the shown PDF's own path: a project PDF's library name can hold another project's PDF
- The question card is rendered into the document body, so its key and pointer events do not reach the selection listeners
- The top bar message stays short and the advice goes elsewhere: the bar is one line high and a long message spills over the page
- The bottom overlay lets pointer events through to the pages; an element in it that is to be clicked or selected turns them on itself

State:
- Chat history and extracted text live as long as the component; nothing is stored here

Facts:
- Mounting it starts the extraction, whether or not the assistant is used: the attach call queues it on a cache miss, unless it failed within the last 10 minutes; one that lacked the extraction programs' environment is tried again with every attach
- Every poll of a mounted or project PDF makes the backend read and hash the whole file, also while the page is hidden
- A failed extraction, an extraction without text and a failed attach request each end the polling; only a remount asks again
- Only a failed extraction is announced in the top bar; the other errors show in the built-in chat and the question card
- A replacing chat does not get this component's extraction state and shows its own
- The whole extracted document goes into the system prompt of every chat turn and every question
- Only mounted files, library PDFs and project PDFs have an extraction; for any other path the assistant shows an error
- Images of the extracted text are loaded from the library by the PDF's file name
- Copy in the empty question field copies the PDF selection, because focus has moved into the card

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/AssistantChat.tsx`](../../../components/content/AssistantChat.tsx.md)
- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/passages/CommentTray.tsx`](../../../components/content/passages/CommentTray.tsx.md)
- [`src/frontend/components/content/passages/PassageCards.tsx`](../../../components/content/passages/PassageCards.tsx.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/useSendComments.ts`](../../../components/content/passages/useSendComments.ts.md)
- [`src/frontend/components/content/pdf/pdfPassages.ts`](../../../components/content/pdf/pdfPassages.ts.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../FilePanel.tsx.md)
- [`src/frontend/hooks/useOutgoing.ts`](../../../hooks/useOutgoing.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/LazyPdfAssistant.ts`](LazyPdfAssistant.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfAssistant`](#interface-PdfAssistant) | function | ×0 | ×0 | Wrap a PDF viewer with an LLM assistant grounded in the PDF's MinerU Markdown. | `src/frontend/features/editor/pdf/PdfAssistant.tsx:96-159` |

<a id="interface-PdfAssistant"></a>

**`PdfAssistant`** · `src/frontend/features/editor/pdf/PdfAssistant.tsx:96-159` · function · ×0 files · ×0 uses

```tsx
export function PdfAssistant({ model, path, chatOpen, onChatOpenChange, renderChat, children }: {
  path: string
  model: string
  chatOpen: boolean
  onChatOpenChange: (open: boolean) => void
  renderChat?: (panel: { width: number; onClose: () => void; outgoing: OutgoingText | null }) => ReactNode
  children: ReactNode
})
```

Wrap a PDF viewer with an LLM assistant grounded in the PDF's MinerU Markdown.

- `chatOpen` shows the chat in the tab's file panel, closing it calls `onChatOpenChange(false)`. Its history lives as long as this component
- `renderChat` replaces that local chat with the owner's, e.g. the PDF's Pi chat, given the panel width, close action and a message to send
- Selected text can be asked about (a one-shot call) and, where the owner's chat takes them, commented on: the comments go there together
