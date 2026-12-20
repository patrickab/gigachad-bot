# `src/frontend/features/editor/pdf/PdfAssistant.tsx`

The PDF assistant: MinerU text extraction (polled until done), selection cards and the side chat of a PDF.

## Directory

- [`src/frontend/features/editor/pdf/`](../pdf.md)

## Imports

- [`src/frontend/components/content/AssistantChat.tsx`](../../../components/content/AssistantChat.tsx.md)
- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/SelectionBubble.tsx`](../../../components/ui/SelectionBubble.tsx.md)
- [`src/frontend/components/ui/ViewSwitch.tsx`](../../../components/ui/ViewSwitch.tsx.md)
- [`src/frontend/features/editor/FilePanel.tsx`](../FilePanel.tsx.md)
- [`src/frontend/features/navigation/TopBarSlots.tsx`](../../navigation/TopBarSlots.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/usePolling.ts`](../../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../../hooks/useSelectionAction.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/pdf/LazyPdfAssistant.ts`](LazyPdfAssistant.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PdfAssistant`](#interface-PdfAssistant) | function | ×0 | ×0 | Wrap a PDF viewer with an LLM assistant grounded in the PDF's MinerU Markdown. | `src/frontend/features/editor/pdf/PdfAssistant.tsx:89-143` |

<a id="interface-PdfAssistant"></a>

**`PdfAssistant`** · `src/frontend/features/editor/pdf/PdfAssistant.tsx:89-143` · function · ×0 files · ×0 uses

```tsx
export function PdfAssistant({ model, path, chatOpen, onChatOpenChange, renderChat, children }: {
  path: string
  model: string
  chatOpen: boolean
  onChatOpenChange: (open: boolean) => void
  renderChat?: (panel: { width: number; onClose: () => void }) => ReactNode
  children: ReactNode
})
```

Wrap a PDF viewer with an LLM assistant grounded in the PDF's MinerU Markdown.

- `chatOpen` shows the chat in the tab's file panel, closing it calls `onChatOpenChange(false)`. Its history lives as long as this component
- `renderChat` replaces that local chat with the owner's, e.g. the PDF's Pi chat, given the panel width and close action
- Selecting text opens a one-shot question card, closed by Escape or any click outside it
