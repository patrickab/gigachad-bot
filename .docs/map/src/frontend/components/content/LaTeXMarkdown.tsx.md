# `src/frontend/components/content/LaTeXMarkdown.tsx`

The app's markdown component: every surface renders markdown through it, loading the real renderer on first use.

The renderer in `markdown/MarkdownRenderer.tsx` is large, so it is kept out of the start page's code and loaded when markdown first shows. Until it is there, the source shows as plain text.

Consumes:
- The renderer registry of `markdown/loadRenderer.ts`

Provides:
- One memoized component for markdown with math, code, diagrams and optional editing
- Plain pre-wrapped source while the renderer is not loaded

Facts:
- A page whose content is markdown, such as the phone's, imports the renderer itself and never shows the plain text

## Directory

- [`src/frontend/components/content/`](../content.md)

## Imports

- [`src/frontend/components/content/markdown/loadRenderer.ts`](markdown/loadRenderer.ts.md)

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
- [`src/frontend/features/factory/AgentPage.tsx`](../../features/factory/AgentPage.tsx.md)
- [`src/frontend/features/factory/ChangelogView.tsx`](../../features/factory/ChangelogView.tsx.md)
- [`src/frontend/features/factory/ReviewStep.tsx`](../../features/factory/ReviewStep.tsx.md)
- [`src/frontend/features/factory/TaskHandoff.tsx`](../../features/factory/TaskHandoff.tsx.md)
- [`src/frontend/features/factory/TaskSession.tsx`](../../features/factory/TaskSession.tsx.md)
- [`src/frontend/features/factory/TaskTimeline.tsx`](../../features/factory/TaskTimeline.tsx.md)
- [`src/frontend/features/factory/TaskView.tsx`](../../features/factory/TaskView.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormCards.tsx`](../../features/factory/panel/BrainstormCards.tsx.md)
- [`src/frontend/features/factory/panel/BrainstormDocument.tsx`](../../features/factory/panel/BrainstormDocument.tsx.md)
- [`src/frontend/features/factory/panel/DecideInbox.tsx`](../../features/factory/panel/DecideInbox.tsx.md)
- [`src/frontend/features/factory/panel/FactoryDocs.tsx`](../../features/factory/panel/FactoryDocs.tsx.md)
- [`src/frontend/features/mobile/canvas/CanvasViewer.tsx`](../../features/mobile/canvas/CanvasViewer.tsx.md)
- [`src/frontend/features/mobile/factory/TaskScreen.tsx`](../../features/mobile/factory/TaskScreen.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../../features/mobile/factory/WaveScreen.tsx.md)
- [`src/frontend/features/mobile/files/MarkdownFileView.tsx`](../../features/mobile/files/MarkdownFileView.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadBriefing.tsx`](../../features/mobile/thread/ThreadBriefing.tsx.md)
- [`src/frontend/features/mobile/thread/transcriptParts.tsx`](../../features/mobile/thread/transcriptParts.tsx.md)
- [`src/frontend/features/notebook/outputRenderers.tsx`](../../features/notebook/outputRenderers.tsx.md)
- [`src/frontend/features/pi/BtwPanel.tsx`](../../features/pi/BtwPanel.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](../../features/pi/FactoryCard.tsx.md)
- [`src/frontend/features/pi/FactoryNoticeRows.tsx`](../../features/pi/FactoryNoticeRows.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](../../features/pi/FoldedContext.tsx.md)
- [`src/frontend/features/pi/InjectedContext.tsx`](../../features/pi/InjectedContext.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../../features/pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](../../features/pi/PrunedContext.tsx.md)
- [`src/frontend/features/pi/RepoWiki.tsx`](../../features/pi/RepoWiki.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](../../features/pi/SubagentMessages.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../../features/pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/findings/FindingPage.tsx`](../../features/pi/findings/FindingPage.tsx.md)
- [`src/frontend/features/pi/openFile.tsx`](../../features/pi/openFile.tsx.md)
- [`src/frontend/features/pi/session-page/BriefingPanel.tsx`](../../features/pi/session-page/BriefingPanel.tsx.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../../features/pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/useThreadSideQuestion.tsx`](../../features/pi/useThreadSideQuestion.tsx.md)
- [`src/frontend/features/plugins/hostApi.ts`](../../features/plugins/hostApi.ts.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../../features/schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/DecisionCard.tsx`](../../features/threads/DecisionCard.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](../../features/threads/WorkspaceSteps.tsx.md)
- [`src/frontend/features/workbench/MarkdownWorkbench.tsx`](../../features/workbench/MarkdownWorkbench.tsx.md)
- [`src/frontend/features/zettelkasten/Note.tsx`](../../features/zettelkasten/Note.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LaTeXMarkdown`](#interface-LaTeXMarkdown) | constant | ×49 | ×78 | Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. | `src/frontend/components/content/LaTeXMarkdown.tsx:11-16` |
| [`FileLinks`](markdown/loadRenderer.ts.md#interface-FileLinks) | re-export | ×9 | ×16 | from src/frontend/components/content/markdown/loadRenderer.ts | `src/frontend/components/content/LaTeXMarkdown.tsx:8` |

<a id="interface-LaTeXMarkdown"></a>

**`LaTeXMarkdown`** · `src/frontend/components/content/LaTeXMarkdown.tsx:11-16` · constant · ×49 files · ×78 uses

```tsx
export const LaTeXMarkdown
```

Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`.

<a id="interface-FileLinks"></a>

**`FileLinks`** · `src/frontend/components/content/LaTeXMarkdown.tsx:8` · re-export · ×9 files · ×16 uses

Defined in [`src/frontend/components/content/markdown/loadRenderer.ts`](markdown/loadRenderer.ts.md#interface-FileLinks)
