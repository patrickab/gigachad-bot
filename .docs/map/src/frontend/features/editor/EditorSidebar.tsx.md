# `src/frontend/features/editor/EditorSidebar.tsx`

AI help while editing: a chat sidebar that rewrites the whole document and a panel that rewrites a selection.

Holds both ways a model edits text in the browser editors, with their system prompts. Neither changes the text by itself: the user applies a reply.

Consumes:
- The shared assistant chat and one-shot model stream, which say when a reply failed

Provides:
- The sidebar's apply hands the full reply over as the new document
- The inline panel's apply hands the reply over as the replacement of the selection

Invariants:
- The prompts must keep asking for raw text only: a reply is applied unfiltered, so fences or explanations would land in the document
- A failed reply offers no apply, since its text is partial

State:
- The sidebar's conversation, kept while the sidebar is closed

Facts:
- The sidebar's system prompt carries the current document text and always calls it Markdown, also for the OCR panel's LaTeX
- Closing the inline panel by Esc or its button aborts a running stream
- The inline panel shows a failure as an alert beside the partial text, the sidebar as the reply's last line

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/AssistantChat.tsx`](../../components/content/AssistantChat.tsx.md)
- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/editor/AssistedConsoleEditor.tsx`](AssistedConsoleEditor.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](OCRPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorSidebar`](#interface-EditorSidebar) | function | ×1 | ×1 | Chat sidebar for AI edits of the document. Apply replaces the whole document with a reply. Closed it keeps its… | `src/frontend/features/editor/EditorSidebar.tsx:38-50` |
| [`InlineEditPanel`](#interface-InlineEditPanel) | function | ×1 | ×1 | Ctrl+I panel: streams a replacement for `selectedText` and applies it on confirm. | `src/frontend/features/editor/EditorSidebar.tsx:60-110` |

<a id="interface-EditorSidebar"></a>

**`EditorSidebar`** · `src/frontend/features/editor/EditorSidebar.tsx:38-50` · function · ×1 files · ×1 uses

```tsx
export function EditorSidebar({ open, content, model, width, onWidthChange, onApply }: EditorSidebarProps)
```

Chat sidebar for AI edits of the document. Apply replaces the whole document with a reply. Closed it keeps its conversation.

<a id="interface-InlineEditPanel"></a>

**`InlineEditPanel`** · `src/frontend/features/editor/EditorSidebar.tsx:60-110` · function · ×1 files · ×1 uses

```tsx
export function InlineEditPanel({ selectedText, model, onApply, onClose }: InlineEditPanelProps)
```

Ctrl+I panel: streams a replacement for `selectedText` and applies it on confirm.
