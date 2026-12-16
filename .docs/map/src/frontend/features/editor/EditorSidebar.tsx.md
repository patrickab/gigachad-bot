# `src/frontend/features/editor/EditorSidebar.tsx`

?

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/AssistantChat.tsx`](../../components/content/AssistantChat.tsx.md)
- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)

## Imported by

- [`src/frontend/features/editor/AssistedConsoleEditor.tsx`](AssistedConsoleEditor.tsx.md)
- [`src/frontend/features/editor/OCRPanel.tsx`](OCRPanel.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditorSidebar`](#interface-EditorSidebar) | function | ×1 | ×1 | Chat sidebar for AI edits of the document. Apply replaces the whole document with a reply. Closed it keeps its… | `src/frontend/features/editor/EditorSidebar.tsx:34-46` |
| [`InlineEditPanel`](#interface-InlineEditPanel) | function | ×1 | ×1 | Ctrl+I panel: streams a replacement for `selectedText` and applies it on confirm. | `src/frontend/features/editor/EditorSidebar.tsx:56-105` |

<a id="interface-EditorSidebar"></a>

**`EditorSidebar`** · `src/frontend/features/editor/EditorSidebar.tsx:34-46` · function · ×1 files · ×1 uses

```tsx
export function EditorSidebar({ open, content, model, width, onWidthChange, onApply }: EditorSidebarProps)
```

Chat sidebar for AI edits of the document. Apply replaces the whole document with a reply. Closed it keeps its conversation.

<a id="interface-InlineEditPanel"></a>

**`InlineEditPanel`** · `src/frontend/features/editor/EditorSidebar.tsx:56-105` · function · ×1 files · ×1 uses

```tsx
export function InlineEditPanel({ selectedText, model, onApply, onClose }: InlineEditPanelProps)
```

Ctrl+I panel: streams a replacement for `selectedText` and applies it on confirm.
