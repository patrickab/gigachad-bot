# `src/frontend/features/conversation/composer/DrawingAttach.tsx`

The message box's drawing dialog, which attaches a drawing as an image or as text read from it by OCR.

Consumes:
- The drawing pad, which uploads the drawing
- The OCR model setting and the OCR panel

Provides:
- In `attach` mode the uploaded drawing goes to `onAttach`
- In `ocr` mode the recognised text goes to `onUpload` as a markdown file
- A failure while confirming shows in the drawing dialog, which stays open

Facts:
- In `ocr` mode the drawing is uploaded too, but not attached
- The OCR panel is portalled to the page body

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/conversation/composer/LazyDrawingCanvas.ts`](LazyDrawingCanvas.ts.md)
- [`src/frontend/features/editor/LazyOCRPanel.ts`](../../editor/LazyOCRPanel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DrawingAttach`](#interface-DrawingAttach) | function | ×1 | ×1 | Open while `mode` is set: "attach" hands the uploaded drawing to `onAttach`, "ocr" its recognised text to `onUpload` as… | `src/frontend/features/conversation/composer/DrawingAttach.tsx:16-57` |
| [`DrawingMode`](#interface-DrawingMode) | type | ×1 | ×1 |  | `src/frontend/features/conversation/composer/DrawingAttach.tsx:13` |

<a id="interface-DrawingAttach"></a>

**`DrawingAttach`** · `src/frontend/features/conversation/composer/DrawingAttach.tsx:16-57` · function · ×1 files · ×1 uses

```tsx
export function DrawingAttach({ mode, chatId, slug, onClose, onAttach, onUpload }: {
  mode: DrawingMode | null
  chatId: string
  slug: string | null
  onClose: () => void
  onAttach: (attachment: Attachment) => void
  onUpload: (file: File) => void
})
```

Open while `mode` is set: "attach" hands the uploaded drawing to `onAttach`, "ocr" its recognised text to `onUpload` as a markdown file. A failure shows in the dialog, which then stays open.

<a id="interface-DrawingMode"></a>

**`DrawingMode`** · `src/frontend/features/conversation/composer/DrawingAttach.tsx:13` · type · ×1 files · ×1 uses

```tsx
export type DrawingMode
```
