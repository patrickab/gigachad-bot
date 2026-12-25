# `src/frontend/components/content/LaTeXMarkdown.tsx`

The app's markdown component: renders text with math, code and diagrams, and optionally lets the user edit it.

Every surface that shows markdown goes through it, so chat answers, documents and previews look and behave alike. It wires the Streamdown renderer to the app's theme, image and file addresses and to the helpers in `markdown/`. Given a change handler it also turns checkboxes, tables and text blocks into editors that write back to the markdown source.

Consumes:
- Streamdown's default remark and rehype plugins, among them its sanitize schema, whose allowed tag names decide which raw HTML shows as text
- The shared chat-ui package for code blocks and diagrams
- The backend root and the file API to resolve image paths, and the canvas scale for mind maps shown inside a canvas

Provides:
- Read-only by default: tables sort by header, a click on a display equation copies its LaTeX
- With a change handler: each edit reports the whole markdown with that edit applied
- Copying a selection yields markdown, and the exact source when everything is selected
- Optional opening of local file links and inline-code paths in the shell instead of navigating
- The end of a stream keeps the mounted nodes, so a text selection and highlighted code survive it

Invariants:
- The `components` and `remarkPlugins` passed to Streamdown must keep their identity between renders, or it re-parses every block
- Dollar escaping runs before math delimiter normalization
- Edits are computed against the latest source held in a ref, never against a source captured at render
- A checkbox's index among the root's task checkboxes must equal its task index in the source
- The address step and the formula step run after the sanitizer

State:
- The latest source sits in a ref that an edit updates at once, so two quick edits do not lose the first
- Whether the text has ever streamed: it then stays in Streamdown's streaming mode until unmounted

Facts:
- An editable checkbox shows what the given text says: a click whose edit the host does not take leaves it as it was
- Loading the module throws when Streamdown's sanitize plugin no longer carries a schema with tag names
- Streamdown draws streaming and static mode as different trees: switching the mode mounts the whole text anew
- A text that never streamed uses static mode
- In streaming mode only the changed markdown blocks are parsed again; in static mode every change parses the whole text
- A list or a table is one block however long it is, so while one streams every change parses all of it again; its formulas are not drawn again
- Without an image directory and file links, links and images with document-relative or scheme-less `//host` addresses show as blocked; with either set the host resolves them and only the sanitizer checks
- Task indexes are read from the DOM at toggle time, because Streamdown re-renders blocks independently
- Table and block editing are off while text is streaming; block editing and the outline are also off in the compact form
- An open cell or block registers an escape layer, so Escape cancels the edit and not the panel around it

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/MissingFile.tsx`](MissingFile.tsx.md)
- [`src/frontend/components/content/markdown/BlockLayer.tsx`](markdown/BlockLayer.tsx.md)
- [`src/frontend/components/content/markdown/Outline.tsx`](markdown/Outline.tsx.md)
- [`src/frontend/components/content/markdown/TableCellEditor.tsx`](markdown/TableCellEditor.tsx.md)
- [`src/frontend/components/content/markdown/addresses.ts`](markdown/addresses.ts.md)
- [`src/frontend/components/content/markdown/anchors.ts`](markdown/anchors.ts.md)
- [`src/frontend/components/content/markdown/boxGlyphs.ts`](markdown/boxGlyphs.ts.md)
- [`src/frontend/components/content/markdown/components.tsx`](markdown/components.tsx.md)
- [`src/frontend/components/content/markdown/formulas.tsx`](markdown/formulas.tsx.md)
- [`src/frontend/components/content/markdown/literalTags.ts`](markdown/literalTags.ts.md)
- [`src/frontend/components/content/markdown/markdown.css`](markdown/markdown.css.md)
- [`src/frontend/components/content/markdown/markdownTables.ts`](markdown/markdownTables.ts.md)
- [`src/frontend/components/content/markdown/math.ts`](markdown/math.ts.md)
- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](markdown/selectionToMarkdown.ts.md)
- [`src/frontend/components/content/markdown/sourceBlocks.ts`](markdown/sourceBlocks.ts.md)
- [`src/frontend/contexts/HostScaleContext.ts`](../../contexts/HostScaleContext.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/fileLinks.ts`](../../lib/fileLinks.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/packages/chat-ui/src/code.css`](../../packages/chat-ui/src/code.css.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/AssistantChat.tsx`](AssistantChat.tsx.md)
- [`src/frontend/components/content/passages/PassageCards.tsx`](passages/PassageCards.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../../features/chat/messages/ChatMessage.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentHoverCard.tsx`](../../features/conversation/preview/AttachmentHoverCard.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](../../features/editor/EditorSidebar.tsx.md)
- [`src/frontend/features/editor/FileViewer.tsx`](../../features/editor/FileViewer.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](../../features/editor/OCRPanel.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/TextDocumentEditor.tsx`](../../features/editor/TextDocumentEditor.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasDocumentAttachment.tsx`](../../features/editor/canvas/attachments/CanvasDocumentAttachment.tsx.md)
- [`src/frontend/features/editor/pdf/PdfAssistant.tsx`](../../features/editor/pdf/PdfAssistant.tsx.md)
- [`src/frontend/features/factory-panel/BrainstormCards.tsx`](../../features/factory-panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory-panel/BrainstormDocument.tsx`](../../features/factory-panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory-panel/DecideInbox.tsx`](../../features/factory-panel/DecideInbox.tsx.md)
- [`src/frontend/features/factory-panel/FactoryDocs.tsx`](../../features/factory-panel/FactoryDocs.tsx.md)
- [`src/frontend/features/factory/AgentWindow.tsx`](../../features/factory/AgentWindow.tsx.md)
- [`src/frontend/features/factory/ChangelogView.tsx`](../../features/factory/ChangelogView.tsx.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](../../features/factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../features/factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](../../features/factory/TaskSession.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/notebook/outputRenderers.tsx`](../../features/notebook/outputRenderers.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../../features/pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](../../features/pi/FactoryCard.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](../../features/pi/FoldedContext.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../../features/pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](../../features/pi/MemoryTool.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](../../features/pi/PrunedContext.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](../../features/pi/SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](../../features/pi/openFile.tsx.md)
- [`src/frontend/features/pi/useThreadFindings.tsx`](../../features/pi/useThreadFindings.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../../features/pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](../../features/plugins/hostApi.ts.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../features/workbench/MarkdownWorkbench.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LaTeXMarkdown`](#interface-LaTeXMarkdown) | constant | ×41 | ×65 | Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. | `src/frontend/components/content/LaTeXMarkdown.tsx:288` |
| [`FileLinks`](#interface-FileLinks) | interface | ×9 | ×17 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/LaTeXMarkdown.tsx:98-102` |

<a id="interface-LaTeXMarkdown"></a>

**`LaTeXMarkdown`** · `src/frontend/components/content/LaTeXMarkdown.tsx:288` · constant · ×41 files · ×65 uses

```tsx
export const LaTeXMarkdown
```

Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`.

<a id="interface-FileLinks"></a>

**`FileLinks`** · `src/frontend/components/content/LaTeXMarkdown.tsx:98-102` · interface · ×9 files · ×17 uses

```tsx
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.
