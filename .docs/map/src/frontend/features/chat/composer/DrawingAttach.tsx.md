# `src/frontend/features/chat/composer/DrawingAttach.tsx`

The drawing attach dialog: a confirmed drawing becomes a chat attachment, or goes to the OCR panel as an image.

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../../contexts/SettingsContext.tsx.md)
- [`src/frontend/features/chat/composer/LazyDrawingCanvas.ts`](LazyDrawingCanvas.ts.md)
- [`src/frontend/features/editor/LazyOCRPanel.ts`](../../editor/LazyOCRPanel.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DrawingAttach`](#interface-DrawingAttach) | function | ×1 | ×1 | The composer's drawing flow while `mode` is set, plus the OCR panel an "ocr" drawing opens. | `src/frontend/features/chat/composer/DrawingAttach.tsx:22-71` |
| [`DrawingMode`](#interface-DrawingMode) | type | ×1 | ×1 | What a confirmed drawing becomes: the image itself, or the markdown the OCR panel reads from it. | `src/frontend/features/chat/composer/DrawingAttach.tsx:14` |

<a id="interface-DrawingAttach"></a>

**`DrawingAttach`** · `src/frontend/features/chat/composer/DrawingAttach.tsx:22-71` · function · ×1 files · ×1 uses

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

The composer's drawing flow while `mode` is set, plus the OCR panel an "ocr" drawing opens.

- "attach" hands the uploaded drawing to `onAttach`
- "ocr" opens the drawing in the OCR panel, whose confirmed output goes to `onUpload` as a markdown file

<a id="interface-DrawingMode"></a>

**`DrawingMode`** · `src/frontend/features/chat/composer/DrawingAttach.tsx:14` · type · ×1 files · ×1 uses

```tsx
export type DrawingMode
```

What a confirmed drawing becomes: the image itself, or the markdown the OCR panel reads from it.
