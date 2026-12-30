# `src/frontend/packages/chat-ui/src/index.ts`

Public surface of the shared chat rendering library: what the rest of the frontend may import from it.

Chat, thread, editor and factory views take code blocks, diagrams, turn cards, list editing and code fencing from here.

Provides:
- One import point for the library's components, hooks and helpers

Facts:
- The click hints and all stylesheets are not exported here: a host imports them by their own path

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md)
- [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](diagramFrame.ts.md)
- [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](diagramPrint.ts.md)
- [`src/frontend/packages/chat-ui/src/fenceCode.ts`](fenceCode.ts.md)
- [`src/frontend/packages/chat-ui/src/listEditing.ts`](listEditing.ts.md)
- [`src/frontend/packages/chat-ui/src/previewHead.ts`](previewHead.ts.md)
- [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](useHighlightedHtml.ts.md)

## Imported by

- [`src/frontend/components/content/markdown/BlockLayer.tsx`](../../../components/content/markdown/BlockLayer.tsx.md)
- [`src/frontend/components/content/markdown/MarkdownRenderer.tsx`](../../../components/content/markdown/MarkdownRenderer.tsx.md)
- [`src/frontend/components/content/markdown/components.tsx`](../../../components/content/markdown/components.tsx.md)
- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](../../../components/content/markdown/selectionToMarkdown.ts.md)
- [`src/frontend/components/content/passages/passageText.ts`](../../../components/content/passages/passageText.ts.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../../../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/components/ui/InlineText.tsx`](../../../components/ui/InlineText.tsx.md)
- [`src/frontend/components/ui/composerEditor/markdownEditing.ts`](../../../components/ui/composerEditor/markdownEditing.ts.md)
- [`src/frontend/features/chat/ChatPair.tsx`](../../../features/chat/ChatPair.tsx.md)
- [`src/frontend/features/chat/toolRenderers.tsx`](../../../features/chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/ConversationTurnCard.tsx`](../../../features/conversation/ConversationTurnCard.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../../../features/conversation/TurnQuestion.tsx.md)
- [`src/frontend/features/conversation/preview/AttachmentView.tsx`](../../../features/conversation/preview/AttachmentView.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../../../features/conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/editor/ConsoleEditor.tsx`](../../../features/editor/ConsoleEditor.tsx.md)
- [`src/frontend/features/editor/RootFileView.tsx`](../../../features/editor/RootFileView.tsx.md)
- [`src/frontend/features/editor/clipboardPaste.ts`](../../../features/editor/clipboardPaste.ts.md)
- [`src/frontend/features/editor/diff/review.ts`](../../../features/editor/diff/review.ts.md)
- [`src/frontend/features/factory/NewTaskDialog.tsx`](../../../features/factory/NewTaskDialog.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../../features/pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/session-page/BriefingPanel.tsx`](../../../features/pi/session-page/BriefingPanel.tsx.md)
- [`src/frontend/features/workbench/quote.ts`](../../../features/workbench/quote.ts.md)
- [`src/frontend/lib/answerSegments.ts`](../../../lib/answerSegments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`fenceCode`](fenceCode.ts.md#interface-fenceCode) | re-export | ×6 | ×7 | from src/frontend/packages/chat-ui/src/fenceCode.ts | `src/frontend/packages/chat-ui/src/index.ts:9` |
| [`CodeBlock`](CodeBlock.tsx.md#interface-CodeBlock) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`TurnSurface`](Turn.tsx.md#interface-TurnSurface) | re-export | ×3 | ×8 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`handleListKey`](listEditing.ts.md#interface-handleListKey) | re-export | ×3 | ×3 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`CodeBlockProps`](CodeBlock.tsx.md#interface-CodeBlockProps) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/CodeBlock.tsx | `src/frontend/packages/chat-ui/src/index.ts:2` |
| [`PREVIEW_HEAD_CHARS`](previewHead.ts.md#interface-PREVIEW_HEAD_CHARS) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`TurnCard`](Turn.tsx.md#interface-TurnCard) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnPreview`](Turn.tsx.md#interface-TurnPreview) | re-export | ×2 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`previewHead`](previewHead.ts.md#interface-previewHead) | re-export | ×2 | ×2 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`CopyAction`](Turn.tsx.md#interface-CopyAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`DiagramFrameProps`](diagramFrame.ts.md#interface-DiagramFrameProps) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/diagramFrame.ts | `src/frontend/packages/chat-ui/src/index.ts:4` |
| [`ForkAction`](Turn.tsx.md#interface-ForkAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`MarkmapDiagram`](MarkmapDiagram.tsx.md#interface-MarkmapDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:6` |
| [`MermaidDiagram`](MermaidDiagram.tsx.md#interface-MermaidDiagram) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/MermaidDiagram.tsx | `src/frontend/packages/chat-ui/src/index.ts:7` |
| [`TextEdit`](listEditing.ts.md#interface-TextEdit) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`TurnAction`](Turn.tsx.md#interface-TurnAction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnHeader`](Turn.tsx.md#interface-TurnHeader) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`TurnRegion`](Turn.tsx.md#interface-TurnRegion) | re-export | ×1 | ×4 | from src/frontend/packages/chat-ui/src/Turn.tsx | `src/frontend/packages/chat-ui/src/index.ts:10` |
| [`drawDiagramForPrint`](diagramPrint.ts.md#interface-drawDiagramForPrint) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/diagramPrint.ts | `src/frontend/packages/chat-ui/src/index.ts:5` |
| [`itemEnd`](listEditing.ts.md#interface-itemEnd) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`listEnter`](listEditing.ts.md#interface-listEnter) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`listTab`](listEditing.ts.md#interface-listTab) | re-export | ×1 | ×2 | from src/frontend/packages/chat-ui/src/listEditing.ts | `src/frontend/packages/chat-ui/src/index.ts:3` |
| [`useHighlightedHtml`](useHighlightedHtml.ts.md#interface-useHighlightedHtml) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/useHighlightedHtml.ts | `src/frontend/packages/chat-ui/src/index.ts:11` |
| [`usePreviewInteraction`](previewHead.ts.md#interface-usePreviewInteraction) | re-export | ×1 | ×1 | from src/frontend/packages/chat-ui/src/previewHead.ts | `src/frontend/packages/chat-ui/src/index.ts:8` |
| [`DiagramFrame`](diagramFrame.ts.md#interface-DiagramFrame) | re-export | ×0 | ×0 | from src/frontend/packages/chat-ui/src/diagramFrame.ts | `src/frontend/packages/chat-ui/src/index.ts:4` |
| [`PrintedDiagram`](diagramPrint.ts.md#interface-PrintedDiagram) | re-export | ×0 | ×0 | from src/frontend/packages/chat-ui/src/diagramPrint.ts | `src/frontend/packages/chat-ui/src/index.ts:5` |

<a id="interface-fenceCode"></a>

**`fenceCode`** · `src/frontend/packages/chat-ui/src/index.ts:9` · re-export · ×6 files · ×7 uses

Defined in [`src/frontend/packages/chat-ui/src/fenceCode.ts`](fenceCode.ts.md#interface-fenceCode)

<a id="interface-CodeBlock"></a>

**`CodeBlock`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md#interface-CodeBlock)

<a id="interface-TurnSurface"></a>

**`TurnSurface`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×3 files · ×8 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-TurnSurface)

<a id="interface-handleListKey"></a>

**`handleListKey`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×3 files · ×3 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](listEditing.ts.md#interface-handleListKey)

<a id="interface-CodeBlockProps"></a>

**`CodeBlockProps`** · `src/frontend/packages/chat-ui/src/index.ts:2` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md#interface-CodeBlockProps)

<a id="interface-PREVIEW_HEAD_CHARS"></a>

**`PREVIEW_HEAD_CHARS`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](previewHead.ts.md#interface-PREVIEW_HEAD_CHARS)

<a id="interface-TurnCard"></a>

**`TurnCard`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-TurnCard)

<a id="interface-TurnPreview"></a>

**`TurnPreview`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×2 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-TurnPreview)

<a id="interface-previewHead"></a>

**`previewHead`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](previewHead.ts.md#interface-previewHead)

<a id="interface-CopyAction"></a>

**`CopyAction`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-CopyAction)

<a id="interface-DiagramFrameProps"></a>

**`DiagramFrameProps`** · `src/frontend/packages/chat-ui/src/index.ts:4` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](diagramFrame.ts.md#interface-DiagramFrameProps)

<a id="interface-ForkAction"></a>

**`ForkAction`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-ForkAction)

<a id="interface-MarkmapDiagram"></a>

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md#interface-MarkmapDiagram)

<a id="interface-MermaidDiagram"></a>

**`MermaidDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:7` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md#interface-MermaidDiagram)

<a id="interface-TextEdit"></a>

**`TextEdit`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](listEditing.ts.md#interface-TextEdit)

<a id="interface-TurnAction"></a>

**`TurnAction`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-TurnAction)

<a id="interface-TurnHeader"></a>

**`TurnHeader`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-TurnHeader)

<a id="interface-TurnRegion"></a>

**`TurnRegion`** · `src/frontend/packages/chat-ui/src/index.ts:10` · re-export · ×1 files · ×4 uses

Defined in [`src/frontend/packages/chat-ui/src/Turn.tsx`](Turn.tsx.md#interface-TurnRegion)

<a id="interface-drawDiagramForPrint"></a>

**`drawDiagramForPrint`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](diagramPrint.ts.md#interface-drawDiagramForPrint)

<a id="interface-itemEnd"></a>

**`itemEnd`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](listEditing.ts.md#interface-itemEnd)

<a id="interface-listEnter"></a>

**`listEnter`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](listEditing.ts.md#interface-listEnter)

<a id="interface-listTab"></a>

**`listTab`** · `src/frontend/packages/chat-ui/src/index.ts:3` · re-export · ×1 files · ×2 uses

Defined in [`src/frontend/packages/chat-ui/src/listEditing.ts`](listEditing.ts.md#interface-listTab)

<a id="interface-useHighlightedHtml"></a>

**`useHighlightedHtml`** · `src/frontend/packages/chat-ui/src/index.ts:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/useHighlightedHtml.ts`](useHighlightedHtml.ts.md#interface-useHighlightedHtml)

<a id="interface-usePreviewInteraction"></a>

**`usePreviewInteraction`** · `src/frontend/packages/chat-ui/src/index.ts:8` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/packages/chat-ui/src/previewHead.ts`](previewHead.ts.md#interface-usePreviewInteraction)

<a id="interface-DiagramFrame"></a>

**`DiagramFrame`** · `src/frontend/packages/chat-ui/src/index.ts:4` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](diagramFrame.ts.md#interface-DiagramFrame)

<a id="interface-PrintedDiagram"></a>

**`PrintedDiagram`** · `src/frontend/packages/chat-ui/src/index.ts:5` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](diagramPrint.ts.md#interface-PrintedDiagram)
