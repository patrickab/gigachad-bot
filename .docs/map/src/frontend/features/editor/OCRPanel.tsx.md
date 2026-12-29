# `src/frontend/features/editor/OCRPanel.tsx`

Full-pane panel that turns an image into LaTeX: streamed text to edit, rendered preview and an AI edit chat.

Opens with an image, streams its LaTeX with a model and hands the text over when the user confirms. The user can correct the text by hand, with inline AI edits or with the chat sidebar, or start again with another pasted image.

Consumes:
- The OCR stream of the backend, through the stream hook
- The device's stored sidebar width

Provides:
- Calls completion once at most, also on key repeat or click plus shortcut, with the text as it is at that moment, which is partial while the stream still runs or after it failed
- Confirming stops a running recognition
- A failed recognition or an unreadable pasted image shown above the text, never inside it

State:
- The image is seeded from the prop once; a later prop change does not replace it

Facts:
- Clearing the image (Alt+R) aborts its stream, and only then does pasting an image start a new run
- Edits made while the text still streams are overwritten by the next token
- Neither the button nor the shortcut confirms while the text is empty or only whitespace

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
- [`src/frontend/features/editor/AssistedConsoleEditor.tsx`](AssistedConsoleEditor.tsx.md)
- [`src/frontend/features/editor/EditorSidebar.tsx`](EditorSidebar.tsx.md)
- [`src/frontend/features/editor/useOcrStream.ts`](useOcrStream.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/LazyOCRPanel.ts`](LazyOCRPanel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OCRPanel`](#interface-OCRPanel) | function | ×0 | ×0 |  | `src/frontend/features/editor/OCRPanel.tsx:27-171` |

<a id="interface-OCRPanel"></a>

**`OCRPanel`** · `src/frontend/features/editor/OCRPanel.tsx:27-171` · function · ×0 files · ×0 uses

```tsx
export function OCRPanel({ image, model, onComplete, onClose }: OCRPanelProps)
```
