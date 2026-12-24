# `src/frontend/features/editor/OCRPanel.tsx`

Full-pane panel that turns an image into LaTeX: streamed text to edit, rendered preview and an AI edit chat.

Opens with an image, streams its LaTeX with a model and hands the text over when the user confirms. The user can correct the text by hand, with inline AI edits or with the chat sidebar, or start again with another pasted image.

Consumes:
- The OCR stream of the backend, through the stream hook
- The device's stored sidebar width

Provides:
- Calls completion once at most with the final text, also on key repeat or click plus shortcut

Invariants:
- The caller must unmount the panel on completion: a running stream stops only then

State:
- The image is seeded from the prop once; a later prop change does not replace it

Facts:
- Clearing the image (Alt+R) aborts its stream, and only then does pasting an image start a new run
- Edits made while the text still streams are overwritten by the next token
- The confirm shortcut also works with no text yet, while the confirm button is disabled then

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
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
| [`OCRPanel`](#interface-OCRPanel) | function | ×0 | ×0 |  | `src/frontend/features/editor/OCRPanel.tsx:23-164` |

<a id="interface-OCRPanel"></a>

**`OCRPanel`** · `src/frontend/features/editor/OCRPanel.tsx:23-164` · function · ×0 files · ×0 uses

```tsx
export function OCRPanel({ image, model, onComplete, onClose }: OCRPanelProps)
```
